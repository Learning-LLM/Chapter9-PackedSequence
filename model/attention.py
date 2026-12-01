"""Multi-head self-attention with RoPE and Megatron-style tensor parallelism."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import parallel_state as mpu
from .context_parallel import gather_kv_from_context_parallel_region, ring_attention
from .mappings import gather_from_sequence_parallel_region
from .nvtx import nvtx_range
from .packed_ring_attention import packed_ring_attention
from .packed_seq_params import PackedSeqParams
from .random import tensor_model_parallel_rng
from .rotary_embedding import apply_rotary_emb
from .tp_layers import ColumnParallelLinear, RowParallelLinear
from .varlen_attention import varlen_attention


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        *,
        sequence_parallel: bool | None = None,
        context_parallel_size: int = 1,
        cp_comm_type: str = "p2p",
        attention_backend: str = "math",
    ) -> None:
        super().__init__()
        tp = mpu.get_tensor_model_parallel_world_size()
        if d_model % tp != 0 or num_heads % tp != 0:
            raise ValueError("d_model and num_heads must be divisible by TP world size")
        # context_parallel_size = 1 inside a CP > 1 world is allowed: such a
        # model attends over whatever (whole) sequence it is given, which is
        # what tools/check_context_parallel.py's reference model does.
        if context_parallel_size not in (1, mpu.get_context_parallel_world_size()):
            raise ValueError(
                f"context_parallel_size ({context_parallel_size}) does not match the "
                f"CP group ({mpu.get_context_parallel_world_size()})"
            )
        self.context_parallel_size = context_parallel_size
        self.cp_comm_type = cp_comm_type
        self.attention_backend = attention_backend

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_heads_per_partition = num_heads // tp
        self.d_head = d_model // num_heads
        self.sequence_parallel = (
            mpu.sequence_parallel_is_enabled()
            if sequence_parallel is None
            else sequence_parallel
        )

        self.q_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.k_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.v_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.out_proj = RowParallelLinear(
            d_model, d_model, bias=True, input_is_parallel=True
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads_per_partition, self.d_head)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.num_heads_per_partition * self.d_head)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """Self-attention on ``x`` of shape ``(batch, seq, d_model)`` or a sequence shard."""
        if self.sequence_parallel:
            with nvtx_range("sp-all-gather"):
                x = gather_from_sequence_parallel_region(x)

        with nvtx_range("qkv-proj"):
            q = self._split_heads(self.q_proj(x))
            k = self._split_heads(self.k_proj(x))
            v = self._split_heads(self.v_proj(x))

        with nvtx_range("rope"):
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        context = self._core_attention(q, k, v, attn_mask, packed_seq_params)

        with nvtx_range("out-proj"):
            out = self.out_proj(self._merge_heads(context))
        # out_proj (row-parallel) all-reduces -> replicated output, so this
        # dropout stays on the default RNG to stay identical across the TP group.
        out = self.resid_dropout(out)
        return out

    def _core_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """``softmax(q kᵀ / √d_head + mask) v`` over this rank's heads.

        ``q``, ``k``, ``v`` and the result are ``(batch, heads/tp, seq, d_head)``.
        Everything before (projections, RoPE) and after (merge, out-proj) is
        position-wise; this is the only step that mixes tokens.

        Under context parallelism ``seq`` is this CP rank's ``S / cp`` tokens.
        ``p2p`` hands the whole step to ring attention, which knows the
        causal pattern from the zigzag layout (``attn_mask`` is ``None``).
        ``all_gather`` fetches every rank's keys and values first, and
        ``attn_mask`` is then ``(S / cp, S)``: this rank's queries against all
        keys, causal by their real positions (built by the Transformer).

        With the ``sdpa`` backend, ``attn_mask = None`` outside the ring means
        plain causal attention, which the fused kernels apply without a mask
        tensor.

        With ``packed_seq_params`` the batch holds several documents per row.
        The ``math`` path gets them as ``attn_mask`` (same document, causal);
        at CP = 1 ``sdpa`` runs the varlen kernels on the documents'
        boundaries instead. Under CP, ``all_gather`` takes the mask on either
        backend, over the gathered keys, and ``p2p`` runs the per-document
        ring (:func:`~model.packed_ring_attention.packed_ring_attention`).
        """
        scale = 1.0 / math.sqrt(self.d_head)
        if packed_seq_params is not None and self.attention_backend == "sdpa" and self.context_parallel_size == 1:
            if self.training and self.attn_dropout.p > 0:
                raise NotImplementedError(
                    "attention dropout on packed sequences needs attention_backend='math'"
                )
            with nvtx_range("varlen-attention"):
                return varlen_attention(q, k, v, packed_seq_params, scale)

        if self.context_parallel_size > 1 and self.cp_comm_type == "p2p":
            fused = self.attention_backend == "sdpa"
            with nvtx_range("cp-ring-attention"):
                if packed_seq_params is not None:
                    return packed_ring_attention(q, k, v, packed_seq_params, scale, fused=fused)
                return ring_attention(q, k, v, scale, fused=fused)

        if self.context_parallel_size > 1:
            with nvtx_range("cp-all-gather-kv"):
                k, v = gather_kv_from_context_parallel_region(k, v)

        if self.attention_backend == "sdpa":
            return self._sdpa(q, k, v, attn_mask, scale)

        with nvtx_range("qk-scores"):
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
            if attn_mask is not None:
                scores = scores + attn_mask

        with nvtx_range("softmax+dropout"):
            attn = F.softmax(scores, dim=-1)
            # attn is over this rank's *own* heads (num_heads_per_partition), a
            # tensor-parallel region: fork to the tp-rank-offset RNG so the mask over
            # the full head set is i.i.d. rather than the same pattern on every rank.
            # p == 0 draws nothing, so skip the fork: swapping generator states is
            # a host-side read of the CUDA RNG, which a CUDA graph capture forbids.
            if self.attn_dropout.p > 0:
                with tensor_model_parallel_rng():
                    attn = self.attn_dropout(attn)

        with nvtx_range("attn-v"):
            return torch.matmul(attn, v)

    def _sdpa(self, q, k, v, attn_mask, scale) -> torch.Tensor:
        dropout_p = self.attn_dropout.p if self.training else 0.0
        with nvtx_range("sdpa"):
            kwargs = dict(attn_mask=attn_mask, is_causal=attn_mask is None, scale=scale)
            if dropout_p == 0.0:
                return F.scaled_dot_product_attention(q, k, v, **kwargs)
            # Same tensor-parallel RNG fork as the math path's attention dropout.
            with tensor_model_parallel_rng():
                return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, **kwargs)
