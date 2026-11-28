"""Causal attention inside each document of a packed batch, on the fused varlen kernels.

The variable-length ("varlen") attention kernels take the batch as one
flattened token dimension, ``(T, heads, d_head)``, plus the document
boundaries ``cu_seqlens``, and attend causally inside each document only. They
never compute a score between two documents, and they need no mask tensor.

The public ``scaled_dot_product_attention`` has no varlen form, so this calls
the aten ops underneath it directly, the same three chapter 8's ring uses:

=================  ========================================  =================
Input dtype        Ops                                       Log-sum-exp
=================  ========================================  =================
bf16 / fp16        ``_cudnn_attention_forward/_backward``    ``(H, T)``
(cuDNN disabled)   ``_flash_attention_forward/_backward``    ``(H, T)``
fp32               ``_efficient_attention_forward/_backward``  ``(docs, H, ⌈max/32⌉·32)``
=================  ========================================  =================

picked by :func:`~model.context_parallel._fused_kernel`, as SDPA itself picks
at CP = 1. Each backward takes the forward's output and log-sum-exp (and its
dropout RNG state, unused at ``p = 0``) and recomputes the probabilities. Two
constraints of the memory-efficient kernel: its log-sum-exp is padded per
document, so it goes back to its backward exactly as it came out, and
``max_seqlen`` may not exceed the total token count, which the row length
never does.
"""

from __future__ import annotations

import torch

from .context_parallel import _fused_kernel
from .packed_seq_params import PackedSeqParams


def _varlen_forward(kernel, q, k, v, cu_q, cu_k, max_q, max_k, scale, causal):
    """``(out, lse, rng_state)`` for ``(T, H, D)`` inputs; ``out`` is in the input dtype."""
    if kernel == "cudnn":
        out, lse, _, _, _, _, seed, offset, _ = torch.ops.aten._cudnn_attention_forward(
            q, k, v, None, cu_q, cu_k, max_q, max_k, True, 0.0, causal, False, scale=scale
        )
        return out, lse, (seed, offset)
    if kernel == "flash":
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k, 0.0, causal, False, scale=scale
        )
        return out, lse, (rng_state, unused)
    out, lse, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), None, cu_q, cu_k, max_q, max_k,
        0.0, 1 if causal else 0, True, scale=scale,
    )
    return out.squeeze(0), lse, (seed, offset)


def _varlen_backward(kernel, grad_out, q, k, v, out, lse, rng_state, cu_q, cu_k, max_q, max_k, scale, causal):
    """``(dq, dk, dv)``, each ``(T, H, D)``, from the forward's ``out``, ``lse`` and RNG state."""
    if kernel == "cudnn":
        seed, offset = rng_state
        return torch.ops.aten._cudnn_attention_backward(
            grad_out, q, k, v, out, lse, seed, offset, None, cu_q, cu_k, max_q, max_k,
            0.0, causal, scale=scale,
        )
    if kernel == "flash":
        rng, unused = rng_state
        return torch.ops.aten._flash_attention_backward(
            grad_out, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, 0.0, causal, rng, unused,
            scale=scale,
        )
    seed, offset = rng_state
    dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
        grad_out.unsqueeze(0), q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), None,
        out.unsqueeze(0), cu_q, cu_k, max_q, max_k, lse, 0.0, seed, offset,
        1 if causal else 0, False, scale=scale,
    )
    return dq.squeeze(0), dk.squeeze(0), dv.squeeze(0)


class _VarlenAttention(torch.autograd.Function):
    """Causal self-attention over ``(T, H, D)`` tokens, inside the documents of ``cu_seqlens``."""

    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen, scale):
        kernel = _fused_kernel(q.dtype)
        out, lse, rng_state = _varlen_forward(
            kernel, q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, scale, causal=True
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, *rng_state)
        ctx.kernel = kernel
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, *rng_state = ctx.saved_tensors
        dq, dk, dv = _varlen_backward(
            ctx.kernel, grad_out.contiguous(), q, k, v, out, lse, rng_state,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen, ctx.scale, causal=True,
        )
        return dq, dk, dv, None, None, None


def varlen_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, packed_seq_params: PackedSeqParams, scale: float
) -> torch.Tensor:
    """``softmax(q kᵀ · scale) v``, causal inside each document of the packed batch.

    ``q``, ``k``, ``v`` and the result are ``(B, H, S, D)``. Autocast is turned
    off inside, after casting to its dtype, as chapter 8's ring does: RoPE
    leaves ``q`` and ``k`` in fp32 and ``v`` in bf16, and autocast would have
    cast them for the kernel anyway.
    """
    batch, heads, seq_len, d_head = q.shape
    device_type = q.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

    def flatten(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).reshape(batch * seq_len, heads, d_head).contiguous()

    with torch.autocast(device_type, enabled=False):
        out = _VarlenAttention.apply(
            flatten(q), flatten(k), flatten(v),
            packed_seq_params.cu_seqlens_flat, packed_seq_params.max_seqlen, scale,
        )
    return out.view(batch, seq_len, heads, d_head).transpose(1, 2)
