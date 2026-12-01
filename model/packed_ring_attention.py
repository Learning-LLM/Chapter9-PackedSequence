"""Ring attention (``cp_comm_type = "p2p"``) over a packed batch.

Chapter 8's ring with its three block rules applied to **every document**.
Under the per-document zigzag split
(:func:`~model.context_parallel.packed_zigzag_indices`) every CP rank holds
chunks ``r`` and ``2·cp − 1 − r`` of each document, early then late, and every
rank's local boundaries are the same, ``cu_seqlens / cp``. So the block of
rank ``src`` lines up document by document with this rank's tokens, and at
ring step ``i`` (``src = (r − i) mod cp``):

* ``src == r`` (the diagonal): every query against every key, causal inside
  each document of the local boundaries;
* ``src < r`` (early keys): every query against the **early half of each
  document** of the block: those chunks all come before this rank's, and the
  late ones all after;
* ``src > r`` (late queries): the **late half of each document** of this
  rank's queries against every key of the block: this rank's early chunk
  comes before all of the block's tokens, its late chunk after them.

Each half-block is exactly half the local tokens, so every shape is static:
the halves are gathered with the indices of
:attr:`~model.packed_seq_params.PackedSeqParams.half_indices`, and the late
queries' results are merged back into their rows with a scatter. The ``math``
blocks take a document mask; the fused blocks run the varlen kernels on the
local or the halved boundaries, and need none.
"""

from __future__ import annotations

import torch

from . import parallel_state as mpu
from .context_parallel import (
    _DIAGONAL,
    _EARLY_KEYS,
    _attention_block,
    _attention_block_grad,
    _block_kind,
    _fused_kernel,
    _merge_into,
    _Ring,
)
from .packed_seq_params import PackedSeqParams
from .varlen_attention import _varlen_backward, _varlen_forward


def _rows(x: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    """``x`` at the ``(B, n)`` positions ``index`` along ``dim``, for ``x`` of ``(…, B, H, S, …)``.

    ``index`` is expanded over the heads and the trailing dims. ``dim`` is the
    sequence dim of ``x``; the batch dim is two before it.
    """
    return x.gather(dim, _expand(index, x, dim))


def _expand(index: torch.Tensor, x: torch.Tensor, dim: int) -> torch.Tensor:
    batch, n = index.shape
    shape = [1] * x.dim()
    shape[dim - 2], shape[dim] = batch, n
    sizes = list(x.shape)
    sizes[dim] = n
    return index.view(shape).expand(sizes)


class _PackedRingAttention(torch.autograd.Function):
    """The ``math`` ring over ``(B, H, S/cp, D)`` blocks, with document masks."""

    @staticmethod
    def forward(ctx, q, k, v, params: PackedSeqParams, scale):
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        diagonal_mask, early_mask, late_mask = params.ring_masks()
        early, late, _ = params.half_indices

        kv = torch.stack((k, v)).contiguous()
        recv = torch.empty_like(kv)
        out = lse = None
        for step in range(cp_size):
            requests = ring.start(kv, recv) if step + 1 < cp_size else []

            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                out, lse = _attention_block(q, kv[0], kv[1], scale, diagonal_mask)
            elif kind == _EARLY_KEYS:
                half = _rows(kv, early, 3)
                _merge_into(out, lse, *_attention_block(q, half[0], half[1], scale, early_mask))
            else:
                block = _attention_block(_rows(q, late, 2), kv[0], kv[1], scale, late_mask)
                late_out, late_lse = _rows(out, late, 2), _rows(lse, late, 2)
                _merge_into(late_out, late_lse, *block)
                out.scatter_(2, _expand(late, out, 2), late_out)
                lse.scatter_(2, _expand(late, lse, 2), late_lse)

            ring.wait(requests)
            kv, recv = recv, kv

        # The backward keeps O in fp32, as chapter 8's math ring does.
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.params = params
        ctx.scale = scale
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        params, scale = ctx.params, ctx.scale
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        diagonal_mask, early_mask, late_mask = params.ring_masks()
        early, late, _ = params.half_indices
        grad_out = grad_out.contiguous()
        delta = (grad_out.float() * out).sum(-1)

        grad_q = torch.zeros_like(q, dtype=torch.float32)
        kv = torch.stack((k, v)).contiguous()
        kv_recv = torch.empty_like(kv)
        grad_kv_recv = grad_kv_requests = None
        for step in range(cp_size):
            kv_requests = ring.start(kv, kv_recv) if step + 1 < cp_size else []

            grad_kv = torch.zeros_like(kv, dtype=torch.float32)
            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                dq, dk, dv = _attention_block_grad(q, kv[0], kv[1], grad_out, lse, delta, scale, diagonal_mask)
                grad_q += dq
                grad_kv[0] += dk
                grad_kv[1] += dv
            elif kind == _EARLY_KEYS:
                half = _rows(kv, early, 3)
                dq, dk, dv = _attention_block_grad(q, half[0], half[1], grad_out, lse, delta, scale, early_mask)
                grad_q += dq
                grad_kv[0].scatter_add_(2, _expand(early, dk, 2), dk)
                grad_kv[1].scatter_add_(2, _expand(early, dv, 2), dv)
            else:
                dq, dk, dv = _attention_block_grad(
                    _rows(q, late, 2), kv[0], kv[1], _rows(grad_out, late, 2),
                    _rows(lse, late, 2), _rows(delta, late, 2), scale, late_mask,
                )
                grad_q.scatter_add_(2, _expand(late, dq, 2), dq)
                grad_kv[0] += dk
                grad_kv[1] += dv

            if grad_kv_requests is not None:
                ring.wait(grad_kv_requests)
                grad_kv += grad_kv_recv
            grad_kv_recv = torch.empty_like(grad_kv)
            grad_kv_requests = ring.start(grad_kv, grad_kv_recv)

            ring.wait(kv_requests)
            kv, kv_recv = kv_recv, kv

        ring.wait(grad_kv_requests)
        return grad_q.to(q.dtype), grad_kv_recv[0].to(k.dtype), grad_kv_recv[1].to(v.dtype), None, None


# --------------------------------------------------------------------------- #
# The fused ring: varlen blocks over the flattened tokens
# --------------------------------------------------------------------------- #


def _efficient_lse_index(cu_q: torch.Tensor, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each query token's ``(document, offset)``: where the memory-efficient kernel keeps its log-sum-exp."""
    cu = cu_q.long()
    token = torch.arange(num_tokens, device=cu.device)
    document = torch.searchsorted(cu[1:].contiguous(), token, right=True)
    return document, token - cu[document]


def _lse_to_tokens(kernel, lse, cu_q, num_tokens):
    """A varlen kernel's log-sum-exp as ``(T, H)`` fp32, one row per query token."""
    if kernel != "efficient":
        return lse.transpose(0, 1)  # (H, T)
    document, offset = _efficient_lse_index(cu_q, num_tokens)
    return lse[document, :, offset]  # (docs, H, padded max_q)


def _lse_from_tokens(kernel, lse, cu_q, max_q):
    """``(T, H)`` back to the layout the kernel's backward takes."""
    if kernel != "efficient":
        return lse.transpose(0, 1).contiguous()
    document, offset = _efficient_lse_index(cu_q, lse.size(0))
    raw = lse.new_zeros(cu_q.numel() - 1, lse.size(1), -(-max_q // 32) * 32)
    raw[document, :, offset] = lse
    return raw


class _PackedRingAttentionVarlen(torch.autograd.Function):
    """The fused ring over ``(T, H, D)`` tokens, ``T = B · S/cp``, on the varlen kernels."""

    @staticmethod
    def forward(ctx, q, k, v, params: PackedSeqParams, scale):
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        kernel = _fused_kernel(q.dtype)
        cu, cu_half = params.cu_seqlens_flat, params.cu_seqlens_half_flat
        local, half = params.max_seqlen, params.max_seqlen // 2
        early, late = params.half_indices_flat

        kv = torch.stack((k, v)).contiguous()
        recv = torch.empty_like(kv)
        out = lse = None
        rng_states = []
        for step in range(cp_size):
            requests = ring.start(kv, recv) if step + 1 < cp_size else []

            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                block_out, block_lse, rng = _varlen_forward(
                    kernel, q, kv[0], kv[1], cu, cu, local, local, scale, causal=True
                )
                out, lse = block_out.float(), _lse_to_tokens(kernel, block_lse, cu, q.size(0)).contiguous()
            elif kind == _EARLY_KEYS:
                keys = kv.index_select(1, early)
                block_out, block_lse, rng = _varlen_forward(
                    kernel, q, keys[0], keys[1], cu, cu_half, local, half, scale, causal=False
                )
                _merge_into(out, lse, block_out.float(), _lse_to_tokens(kernel, block_lse, cu, q.size(0)))
            else:
                block_out, block_lse, rng = _varlen_forward(
                    kernel, q.index_select(0, late), kv[0], kv[1], cu_half, cu, half, local, scale, causal=False
                )
                late_out, late_lse = out.index_select(0, late), lse.index_select(0, late)
                _merge_into(late_out, late_lse, block_out.float(), _lse_to_tokens(kernel, block_lse, cu_half, late.numel()))
                out.index_copy_(0, late, late_out)
                lse.index_copy_(0, late, late_lse)
            rng_states.append(rng)

            ring.wait(requests)
            kv, recv = recv, kv

        result = out.to(q.dtype)
        # The kernels' backward takes O in the input dtype, as in chapter 8's fused ring.
        ctx.save_for_backward(q, k, v, result, lse)
        ctx.params, ctx.scale, ctx.kernel, ctx.rng_states = params, scale, kernel, rng_states
        return result

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        params, scale, kernel = ctx.params, ctx.scale, ctx.kernel
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        cu, cu_half = params.cu_seqlens_flat, params.cu_seqlens_half_flat
        local, half = params.max_seqlen, params.max_seqlen // 2
        early, late = params.half_indices_flat
        grad_out = grad_out.contiguous()
        lse_all = _lse_from_tokens(kernel, lse, cu, local)
        late_q, late_grad_out, late_out = (x.index_select(0, late) for x in (q, grad_out, out))
        lse_late = _lse_from_tokens(kernel, lse.index_select(0, late), cu_half, half)

        grad_q = torch.zeros_like(q, dtype=torch.float32)
        kv = torch.stack((k, v)).contiguous()
        kv_recv = torch.empty_like(kv)
        grad_kv_recv = grad_kv_requests = None
        for step in range(cp_size):
            kv_requests = ring.start(kv, kv_recv) if step + 1 < cp_size else []

            grad_kv = torch.zeros_like(kv, dtype=torch.float32)
            rng = ctx.rng_states[step]
            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                dq, dk, dv = _varlen_backward(
                    kernel, grad_out, q, kv[0], kv[1], out, lse_all, rng, cu, cu, local, local, scale, causal=True
                )
                grad_q += dq
                grad_kv[0] += dk
                grad_kv[1] += dv
            elif kind == _EARLY_KEYS:
                keys = kv.index_select(1, early)
                dq, dk, dv = _varlen_backward(
                    kernel, grad_out, q, keys[0], keys[1], out, lse_all, rng, cu, cu_half, local, half, scale,
                    causal=False,
                )
                grad_q += dq
                grad_kv[0].index_add_(0, early, dk.float())
                grad_kv[1].index_add_(0, early, dv.float())
            else:
                dq, dk, dv = _varlen_backward(
                    kernel, late_grad_out, late_q, kv[0], kv[1], late_out, lse_late, rng, cu_half, cu, half, local,
                    scale, causal=False,
                )
                grad_q.index_add_(0, late, dq.float())
                grad_kv[0] += dk
                grad_kv[1] += dv

            if grad_kv_requests is not None:
                ring.wait(grad_kv_requests)
                grad_kv += grad_kv_recv
            grad_kv_recv = torch.empty_like(grad_kv)
            grad_kv_requests = ring.start(grad_kv, grad_kv_recv)

            ring.wait(kv_requests)
            kv, kv_recv = kv_recv, kv

        ring.wait(grad_kv_requests)
        return grad_q.to(q.dtype), grad_kv_recv[0].to(k.dtype), grad_kv_recv[1].to(v.dtype), None, None


def packed_ring_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    packed_seq_params: PackedSeqParams,
    scale: float,
    *,
    fused: bool = False,
) -> torch.Tensor:
    """``softmax(q kᵀ · scale) v``, causal inside each document, via the CP ring.

    ``q``, ``k``, ``v`` and the result are ``(B, H, S/cp, D)``: this rank's
    tokens of every document, early chunk then late chunk. As in chapter 8's
    ring, autocast is turned off inside after casting to its dtype, and the
    softmax statistics and accumulators are fp32. ``fused`` runs every block
    on the varlen kernels (:mod:`model.varlen_attention`) instead of masked
    matmuls.
    """
    device_type = q.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    with torch.autocast(device_type, enabled=False):
        if not fused:
            return _PackedRingAttention.apply(q, k, v, packed_seq_params, scale)
        batch, heads, seq_len, d_head = q.shape

        def flatten(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(batch * seq_len, heads, d_head).contiguous()

        out = _PackedRingAttentionVarlen.apply(flatten(q), flatten(k), flatten(v), packed_seq_params, scale)
    return out.view(batch, seq_len, heads, d_head).transpose(1, 2)
