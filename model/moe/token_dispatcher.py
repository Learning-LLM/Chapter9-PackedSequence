"""The token dispatcher: reorder tokens so each expert gets a dense matmul.

A router produces a *scattered* assignment — token 0 might go to experts {2, 5},
token 1 to {2, 7}, etc. The experts, though, want a contiguous block of "all my
tokens" to run a single matmul. The dispatcher bridges the two:

* ``dispatch``  — flatten ``(batch, seq, hidden)`` to ``(tokens, hidden)``,
  replicate each token once per selected expert, and sort by expert so the
  experts can ``split`` the result into per-expert chunks.
* ``combine``   — scatter the expert outputs back to their original token
  positions, weighting each by the router probability and summing a token's
  top-k contributions.

Two dispatchers live here:

:class:`MoETokenDispatcher`
    Purely local, for ``moe_token_dispatcher_type="allgather"`` (chapter 6):
    the MoE layer has already all-gathered the sequence, so every rank holds
    every token and every expert.

:class:`MoEAlltoAllTokenDispatcher`
    Megatron's dispatcher of the same name, for expert parallelism. Tokens
    travel over an all-to-all to the EP rank that holds their expert, are
    all-gathered over TP so both halves of an expert see them, and come back
    the same way. The README's phase 2 section walks one layer through it.

With ``compiled=True`` the permutations run as ``torch.compile``'d graphs (see
:func:`~model.moe.moe_utils.permute_indexed`); the result is the same.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import parallel_state as mpu
from ..mappings import all_to_all, gather_along_first_dim, reduce_scatter_along_first_dim
from ..nvtx import nvtx_range
from .moe_utils import (
    compiled_permute_indexed,
    compiled_permute_padded,
    compiled_unpermute_indexed,
    get_capacity,
    permute,
    permute_indexed,
    permute_padded,
    unpermute,
    unpermute_indexed,
)


class MoETokenDispatcher:
    """Local (no expert-parallel) permute/unpermute around the experts."""

    def __init__(self, num_experts: int, topk: int, compiled: bool = False) -> None:
        self.num_experts = num_experts
        self.topk = topk
        self.compiled = compiled
        # Saved between dispatch() and combine() for one forward pass.
        self._routing_map: torch.Tensor | None = None
        self._probs: torch.Tensor | None = None
        self._permuted_probs: torch.Tensor | None = None
        self._sorted_indices: torch.Tensor | None = None
        self._restore_shape: torch.Size | None = None

    def dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Permute ``(num_tokens, hidden)`` tokens into expert-contiguous order.

        Returns ``(permuted_tokens, tokens_per_expert)`` where
        ``tokens_per_expert[i]`` is how many rows expert ``i`` owns (the split
        sizes the :class:`~model.moe.experts.Experts` loop consumes).
        """
        self._restore_shape = hidden_states.shape
        num_out_tokens = hidden_states.shape[0] * self.topk

        if self.compiled:
            permuted_tokens, self._permuted_probs, self._sorted_indices, tokens_per_expert = (
                compiled_permute_indexed(hidden_states, probs, routing_map, num_out_tokens)
            )
            return permuted_tokens, tokens_per_expert

        self._routing_map = routing_map
        self._probs = probs
        tokens_per_expert = routing_map.sum(dim=0)
        permuted_tokens, sorted_indices = permute(
            hidden_states, routing_map, num_out_tokens=num_out_tokens
        )
        self._sorted_indices = sorted_indices
        return permuted_tokens, tokens_per_expert

    def combine(self, expert_output: torch.Tensor) -> torch.Tensor:
        """Scatter expert outputs back to token order, weighted by router probs."""
        if self.compiled:
            output = compiled_unpermute_indexed(
                expert_output,
                self._permuted_probs,
                self._sorted_indices,
                self._restore_shape[0],
            )
        else:
            output = unpermute(
                expert_output,
                self._sorted_indices,
                restore_shape=self._restore_shape,
                probs=self._probs,
                routing_map=self._routing_map,
            )
        self._routing_map = self._probs = self._permuted_probs = None
        self._sorted_indices = self._restore_shape = None
        return output


class _Splits(NamedTuple):
    """One layer's split sizes, all read off the gathered count table."""

    input: list[int]  # [ep] rows I send to each EP rank
    output: list[int]  # [ep] rows I receive from each EP rank
    output_tp: list[int]  # [tp] rows each rank of my TP group received
    chunks: list[int]  # [tp * ep * L] the all-gathered rows, chunked by (tp, source ep, local expert)


def _sort_chunks(x: torch.Tensor, sizes: list[int], order: list[int]) -> torch.Tensor:
    """Megatron's ``sort_chunks_by_idxs``: split ``x`` by ``sizes``, concatenate in ``order``."""
    chunks = torch.split(x, sizes)
    return torch.cat([chunks[i] for i in order])


def _comm_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype the experts will compute in. Sending tokens in it halves the bytes."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


class MoEAlltoAllTokenDispatcher:
    """Megatron's ``MoEAlltoAllTokenDispatcher``.

    ``dispatch`` takes this rank's ``(T, H)`` tokens (a sequence shard under SP)
    and returns the rows routed to *this rank's* experts, from every rank of its
    TP × EP group, sorted by local expert, with their router probabilities.
    ``combine`` is the mirror image and returns ``(T, H)``.

    **Dropless** (the default), every split size comes from one all-gather of
    the per-expert token counts over TP × EP, followed by one device-to-host
    copy, so all ranks derive mutually consistent sizes. With TP = EP = 1 there
    is nothing to exchange and no host sync, and the dispatcher reduces to a
    local permutation. With a capacity but no padding the router has dropped
    tokens, so even the local row count must be read on the host first.

    **Drop-and-pad** (``moe_pad_expert_input_to_capacity``): the router has
    given every expert exactly ``capacity`` of this rank's tokens, so every size
    is a constant. Nothing is exchanged but the tokens, nothing reaches the
    host, and permutation 2 is a fixed reshape. The whole layer can then be
    captured in a CUDA graph.
    """

    def __init__(self, config, local_expert_indices: range) -> None:
        self.num_experts = config.num_moe_experts
        self.topk = config.moe_router_topk
        self.compiled = config.moe_compile_routing
        self.drops_tokens = config.moe_expert_capacity_factor is not None
        self.drop_and_pad = config.moe_pad_expert_input_to_capacity
        self.capacity_factor = config.moe_expert_capacity_factor
        self.local_expert_indices = local_expert_indices
        self.num_local_experts = len(local_expert_indices)
        self.tp_size = mpu.get_tensor_model_parallel_world_size()
        self.ep_size = mpu.get_expert_model_parallel_world_size()
        self.tp_rank = mpu.get_tensor_model_parallel_rank()
        self.ep_rank = mpu.get_expert_model_parallel_rank()
        self.communicates = self.tp_size * self.ep_size > 1

        tp, ep, num_local = self.tp_size, self.ep_size, self.num_local_experts
        # The all-gathered rows arrive in chunks ordered (tp, source ep, local
        # expert); the experts want them ordered (local expert, tp, source ep).
        self._sort_order = [
            (t * ep + e) * num_local + l for l in range(num_local) for t in range(tp) for e in range(ep)
        ]
        self._restore_order = [
            l * tp * ep + t * ep + e for t in range(tp) for e in range(ep) for l in range(num_local)
        ]
        # Saved between dispatch() and combine() for one forward pass.
        self._sorted_indices: torch.Tensor | None = None
        self._num_tokens: int | None = None
        self._output_dtype: torch.dtype | None = None
        self._splits: _Splits | None = None
        self._capacity: int | None = None

    def _gather_counts(self, local_counts: torch.Tensor) -> torch.Tensor:
        """``[tp, ep, E]``: how many tokens every rank of my TP × EP group routed to each expert."""
        if not self.communicates:
            return local_counts.view(1, 1, -1)
        gathered = local_counts.new_empty(self.ep_size * self.tp_size, self.num_experts)
        dist.all_gather_into_tensor(
            gathered, local_counts.contiguous(), group=mpu.get_expert_tensor_and_model_parallel_group()
        )
        # The group is listed ep-major, tp-minor.
        return gathered.view(self.ep_size, self.tp_size, self.num_experts).transpose(0, 1)

    def _split_sizes(self, table: list[list[list[int]]]) -> _Splits:
        start, num_local = self.local_expert_indices.start, self.num_local_experts
        mine = table[self.tp_rank][self.ep_rank]
        # [tp][source ep][local expert]: who sends how much to my experts.
        local = [[row[start : start + num_local] for row in per_ep] for per_ep in table]
        return _Splits(
            input=[sum(mine[e * num_local : (e + 1) * num_local]) for e in range(self.ep_size)],
            output=[sum(counts) for counts in local[self.tp_rank]],
            output_tp=[sum(sum(counts) for counts in per_ep) for per_ep in local],
            chunks=[n for per_ep in local for counts in per_ep for n in counts],
        )

    def dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Send each token to its experts.

        Returns ``(tokens, tokens_per_expert, permuted_probs)``: the rows for
        this rank's local experts sorted by expert, ``(num_local_experts,)``
        counts on the device, and each row's router probability.
        """
        if self.drop_and_pad:
            return self._dispatch_padded(hidden_states, probs, routing_map)
        num_tokens = hidden_states.shape[0]
        with nvtx_range("count all-gather"):
            counts = self._gather_counts(routing_map.sum(dim=0))
            start, stop = self.local_expert_indices.start, self.local_expert_indices.stop
            tokens_per_expert = counts[:, :, start:stop].sum(dim=(0, 1))

        table = None
        num_out_tokens = num_tokens * self.topk
        if self.drops_tokens:
            # Dropped tokens leave fewer than num_tokens * topk rows, and
            # permutation 1 needs to know how many before it can run.
            with nvtx_range("split-size sync"):
                table = counts.tolist()
            num_out_tokens = sum(table[self.tp_rank][self.ep_rank])

        # Dropless, this is queued before the host sync below, so the GPU has
        # work while the CPU waits for the counts.
        with nvtx_range("permutation 1"):
            permute_fn = compiled_permute_indexed if self.compiled else permute_indexed
            tokens, permuted_probs, self._sorted_indices, _ = permute_fn(
                hidden_states, probs, routing_map, num_out_tokens
            )
            tokens = tokens.to(_comm_dtype(tokens))
        self._num_tokens = num_tokens
        self._output_dtype = hidden_states.dtype
        self._splits = None
        if not self.communicates:
            return tokens, tokens_per_expert, permuted_probs

        if table is None:
            with nvtx_range("split-size sync"):
                # The one device-to-host copy per layer: collectives need Python sizes.
                table = counts.tolist()
        splits = self._split_sizes(table)
        self._splits = splits
        with nvtx_range("ep all-to-all"):
            ep_group = mpu.get_expert_model_parallel_group()
            tokens = all_to_all(ep_group, tokens, splits.output, splits.input)
            permuted_probs = all_to_all(ep_group, permuted_probs, splits.output, splits.input)
        with nvtx_range("tp all-gather"):
            tp_group = mpu.get_tensor_model_parallel_group()
            tokens = gather_along_first_dim(tokens, tp_group, splits.output_tp)
            permuted_probs = gather_along_first_dim(permuted_probs, tp_group, splits.output_tp)
        if self.num_local_experts > 1:
            with nvtx_range("permutation 2"):
                tokens = _sort_chunks(tokens, splits.chunks, self._sort_order)
                permuted_probs = _sort_chunks(permuted_probs, splits.chunks, self._sort_order)
        return tokens, tokens_per_expert, permuted_probs

    def _dispatch_padded(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`dispatch` for drop-and-pad: the same steps, every size a constant.

        Each rank sends ``capacity`` rows per expert, so each split is
        ``num_local_experts * capacity`` rows and each local expert receives
        ``tp * ep * capacity``. All ranks of the TP × EP group route the same
        number of tokens (one micro-batch each), so they agree on ``capacity``
        without exchanging anything.
        """
        num_tokens = hidden_states.shape[0]
        capacity = get_capacity(num_tokens, self.topk, self.num_experts, self.capacity_factor)
        with nvtx_range("permutation 1"):
            permute_fn = compiled_permute_padded if self.compiled else permute_padded
            tokens, permuted_probs, self._sorted_indices = permute_fn(
                hidden_states, probs, routing_map, capacity
            )
            tokens = tokens.to(_comm_dtype(tokens))
        self._num_tokens = num_tokens
        self._output_dtype = hidden_states.dtype
        self._splits = None
        self._capacity = capacity
        tp, ep, num_local = self.tp_size, self.ep_size, self.num_local_experts
        tokens_per_expert = torch.full(
            (num_local,), tp * ep * capacity, dtype=torch.long, device=tokens.device
        )
        if not self.communicates:
            return tokens, tokens_per_expert, permuted_probs

        with nvtx_range("ep all-to-all"):
            ep_group = mpu.get_expert_model_parallel_group()
            tokens = all_to_all(ep_group, tokens)
            permuted_probs = all_to_all(ep_group, permuted_probs)
        with nvtx_range("tp all-gather"):
            tp_group = mpu.get_tensor_model_parallel_group()
            tokens = gather_along_first_dim(tokens, tp_group)
            permuted_probs = gather_along_first_dim(permuted_probs, tp_group)
        if num_local > 1:
            with nvtx_range("permutation 2"):
                # (tp, source ep, local expert) -> (local expert, tp, source ep)
                tokens = tokens.view(tp * ep, num_local, capacity, -1).transpose(0, 1)
                tokens = tokens.reshape(-1, hidden_states.shape[-1])
                permuted_probs = permuted_probs.view(tp * ep, num_local, capacity)
                permuted_probs = permuted_probs.transpose(0, 1).reshape(-1)
        return tokens, tokens_per_expert, permuted_probs

    def _combine_padded(self, y: torch.Tensor) -> torch.Tensor:
        """The mirror image of :meth:`_dispatch_padded`."""
        if self.communicates:
            tp, ep, num_local = self.tp_size, self.ep_size, self.num_local_experts
            if num_local > 1:
                with nvtx_range("unpermutation 2"):
                    y = y.view(num_local, tp * ep, self._capacity, -1).transpose(0, 1)
                    y = y.reshape(-1, y.shape[-1])
            if tp > 1:
                with nvtx_range("tp reduce-scatter"):
                    dtype = y.dtype
                    y = reduce_scatter_along_first_dim(
                        y.float(), mpu.get_tensor_model_parallel_group()
                    ).to(dtype)
            with nvtx_range("ep all-to-all"):
                y = all_to_all(mpu.get_expert_model_parallel_group(), y)
        with nvtx_range("unpermutation 1"):
            unpermute_fn = compiled_unpermute_indexed if self.compiled else unpermute_indexed
            output = unpermute_fn(y.to(self._output_dtype), None, self._sorted_indices, self._num_tokens)
        self._sorted_indices = self._num_tokens = self._output_dtype = self._capacity = None
        return output

    def combine(self, expert_output: torch.Tensor) -> torch.Tensor:
        """Bring the expert outputs back to their tokens; returns ``(T, H)``."""
        if self.drop_and_pad:
            return self._combine_padded(expert_output)
        splits = self._splits
        y = expert_output
        if splits is not None:
            if self.num_local_experts > 1:
                with nvtx_range("unpermutation 2"):
                    sorted_sizes = [splits.chunks[i] for i in self._sort_order]
                    y = _sort_chunks(y, sorted_sizes, self._restore_order)
            if self.tp_size > 1:
                with nvtx_range("tp reduce-scatter"):
                    # Sum the TP halves' partial fc2 outputs in fp32, as Megatron does.
                    dtype = y.dtype
                    y = reduce_scatter_along_first_dim(
                        y.float(), mpu.get_tensor_model_parallel_group(), splits.output_tp
                    ).to(dtype)
            with nvtx_range("ep all-to-all"):
                y = all_to_all(mpu.get_expert_model_parallel_group(), y, splits.input, splits.output)
        with nvtx_range("unpermutation 1"):
            unpermute_fn = compiled_unpermute_indexed if self.compiled else unpermute_indexed
            output = unpermute_fn(y.to(self._output_dtype), None, self._sorted_indices, self._num_tokens)
        self._sorted_indices = self._num_tokens = self._output_dtype = self._splits = None
        return output
