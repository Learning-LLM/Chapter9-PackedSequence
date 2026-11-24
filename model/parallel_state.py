"""Model-parallel process groups (simplified Megatron-style ``parallel_state``).

This chapter supports **tensor parallelism (TP)**, **context parallelism (CP)**,
**pipeline parallelism (PP)**, **data parallelism (DP)** and **expert
parallelism (EP)** (plus optional sequence parallelism on top of TP).

Ranks are laid out with TP **innermost**, then CP, then DP, and PP
**outermost** — Megatron's ``tp-cp-dp-pp`` ordering (its ``tp-cp-ep-dp-pp``
with the expert axis left out of the dense numbering). For a process with
indices ``(pp, dp, cp, tp)`` the global rank is::

    rank = pp * (dp_size * cp_size * tp_size) + (dp * cp_size + cp) * tp_size + tp

CP sits right outside TP because, after TP, it is the most
bandwidth-hungry axis: every attention layer passes keys and values around
the CP group. Keeping its members adjacent keeps them on one node's NVLink.

Example — ``world_size=8``, ``tp=2``, ``cp=2``, ``pp=1`` (so ``dp=2``):

* TP groups (split each layer's weights): ``[0,1] [2,3] [4,5] [6,7]``
* CP groups (split each sequence; attention exchanges K/V):
  ``[0,2] [1,3] [4,6] [5,7]``
* DP groups (read different batches): ``[0,4] [1,5] [2,6] [3,7]``
* DP x CP groups (hold replicas of the same weights; gradient all-reduce):
  ``[0,2,4,6] [1,3,5,7]``
* TP x CP groups (every token of one sequence; the router's load statistics):
  ``[0,1,2,3] [4,5,6,7]``

**CP ranks are weight replicas, like DP ranks.** They hold the same
parameters and see different tokens — different pieces of the same sequences
rather than different sequences. So for everything except attention and data
loading they behave as extra DP ranks: gradients are averaged over DP x CP.

**Expert parallelism is carved out of DP x CP.** The expert layers use a
second numbering of the same GPUs, Megatron's ``tp-ep-dp-pp`` order with
expert tensor parallelism equal to TP and no CP axis::

    rank = pp * (dp_size * cp_size * tp_size) + (edp * ep_size + ep) * tp_size + tp

so ``dp * cp_size + cp = edp * ep_size + ep``: the combined DP x CP index
splits into an expert-parallel index ``ep`` (which experts this rank holds) and
an expert-data-parallel index ``edp`` (which replica of those experts it is).
Two ranks that are weight replicas for attention can therefore hold *different*
experts. At ``cp=1`` this is exactly chapter 7's ``dp = edp * ep_size + ep``.

Example — ``world_size=8``, ``tp=2``, ``ep=2``, ``cp=1``, ``pp=1`` (so ``dp=4``, ``edp=2``):

* EP groups (the token all-to-all): ``[0,2] [1,3] [4,6] [5,7]``
* EDP groups (expert gradient all-reduce): ``[0,4] [1,5] [2,6] [3,7]``
* TP x EP groups (per-expert count exchange): ``[0,1,2,3] [4,5,6,7]``

With ``tp=2``, ``cp=2``, ``ep=2`` (``dp=2``, ``edp=2``) the EP groups are the
CP groups ``[0,2] [1,3] [4,6] [5,7]``: the two halves of a sequence trade
tokens with each other.

Call ``initialize_model_parallel()`` once after ``dist.init_process_group()``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

# Process groups (Megatron naming).
_TENSOR_MODEL_PARALLEL_GROUP = None
_CONTEXT_PARALLEL_GROUP = None
_DATA_PARALLEL_GROUP = None
# DP x CP: every rank holding a replica of the same dense weights.
_DATA_PARALLEL_GROUP_WITH_CP = None
# TP x CP: every rank holding a piece of the same sequences.
_TENSOR_AND_CONTEXT_PARALLEL_GROUP = None
_PIPELINE_MODEL_PARALLEL_GROUP = None
# TP x PP: every rank holding a different piece of one dense model replica.
_MODEL_PARALLEL_GROUP = None
_EXPERT_MODEL_PARALLEL_GROUP = None
_EXPERT_DATA_PARALLEL_GROUP = None
_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = None
# TP x EP x PP: every rank holding a different piece of one expert replica.
_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = None

# Global-rank lists for the pipeline this process belongs to (ordered by stage).
_PIPELINE_GLOBAL_RANKS: list[int] | None = None
# Global ranks of this process's CP group, in CP-rank order (the attention ring).
_CONTEXT_PARALLEL_GLOBAL_RANKS: list[int] | None = None

# Cached sizes / ranks for the current process.
_TENSOR_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_TENSOR_MODEL_PARALLEL_RANK: int | None = None
_CONTEXT_PARALLEL_WORLD_SIZE: int | None = None
_CONTEXT_PARALLEL_RANK: int | None = None
_DATA_PARALLEL_WORLD_SIZE: int | None = None
_DATA_PARALLEL_RANK: int | None = None
_PIPELINE_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_PIPELINE_MODEL_PARALLEL_RANK: int | None = None
_EXPERT_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_EXPERT_MODEL_PARALLEL_RANK: int | None = None
_EXPERT_DATA_PARALLEL_WORLD_SIZE: int | None = None
_EXPERT_DATA_PARALLEL_RANK: int | None = None

# Whether sequence parallelism is enabled (activations split along sequence).
_SEQUENCE_PARALLEL: bool = False


def initialize_model_parallel(
    tensor_model_parallel_size: int,
    pipeline_model_parallel_size: int = 1,
    *,
    expert_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    sequence_parallel: bool = False,
) -> None:
    """Build the dense (TP, CP, DP, PP) and expert (EP, EDP) groups from the world."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _CONTEXT_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP_WITH_CP
    global _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    global _PIPELINE_MODEL_PARALLEL_GROUP
    global _MODEL_PARALLEL_GROUP
    global _EXPERT_MODEL_PARALLEL_GROUP
    global _EXPERT_DATA_PARALLEL_GROUP
    global _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP
    global _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP
    global _PIPELINE_GLOBAL_RANKS
    global _CONTEXT_PARALLEL_GLOBAL_RANKS
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _CONTEXT_PARALLEL_WORLD_SIZE
    global _CONTEXT_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    global _PIPELINE_MODEL_PARALLEL_RANK
    global _EXPERT_MODEL_PARALLEL_WORLD_SIZE
    global _EXPERT_MODEL_PARALLEL_RANK
    global _EXPERT_DATA_PARALLEL_WORLD_SIZE
    global _EXPERT_DATA_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    if not dist.is_initialized():
        raise RuntimeError("Call dist.init_process_group() before initialize_model_parallel().")

    if _TENSOR_MODEL_PARALLEL_GROUP is not None:
        raise RuntimeError("Model parallel groups are already initialized.")

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    tp = tensor_model_parallel_size
    pp = pipeline_model_parallel_size
    ep = expert_model_parallel_size
    cp = context_parallel_size
    if tp < 1 or pp < 1 or ep < 1 or cp < 1:
        raise ValueError("tensor/pipeline/expert/context parallel sizes must be >= 1")
    if world_size % (tp * cp * pp) != 0:
        raise RuntimeError(
            f"world_size ({world_size}) must be divisible by tensor_model_parallel_size * "
            f"context_parallel_size * pipeline_model_parallel_size ({tp * cp * pp})"
        )

    dp = world_size // (tp * cp * pp)
    if (dp * cp) % ep != 0:
        raise RuntimeError(
            f"data-parallel x context-parallel size ({dp} x {cp}) must be divisible by "
            f"expert_model_parallel_size ({ep}): expert parallelism is carved out "
            "of data and context parallelism"
        )
    edp = dp * cp // ep

    def global_rank(pp_idx: int, dp_idx: int, cp_idx: int, tp_idx: int) -> int:
        return pp_idx * (dp * cp * tp) + (dp_idx * cp + cp_idx) * tp + tp_idx

    def expert_global_rank(pp_idx: int, edp_idx: int, ep_idx: int, tp_idx: int) -> int:
        # The expert numbering reuses the dense one's DP x CP slot.
        return pp_idx * (dp * cp * tp) + (edp_idx * ep + ep_idx) * tp + tp_idx

    # dist.new_group is collective over the whole world: every rank must create
    # every group, in the same order, even the ones it is not a member of.
    def new_groups(rank_lists):
        mine = None
        my_ranks = None
        for ranks in rank_lists:
            group = dist.new_group(ranks)
            if rank in ranks:
                mine, my_ranks = group, ranks
        assert mine is not None
        return mine, my_ranks

    # TP groups: consecutive ranks (same tokens, split weights).
    my_tp_group, _ = new_groups(
        [global_rank(p, d, c, t) for t in range(tp)]
        for p in range(pp)
        for d in range(dp)
        for c in range(cp)
    )
    # CP groups: same (pp, dp, tp), varying cp — the pieces of one batch's
    # sequences. Listed in CP-rank order, which is the attention ring's order.
    my_cp_group, my_cp_ranks = new_groups(
        [global_rank(p, d, c, t) for c in range(cp)]
        for p in range(pp)
        for d in range(dp)
        for t in range(tp)
    )
    # DP groups: same (pp, cp, tp), varying dp (different batches). Only the
    # data loader uses these; at cp = 1 they are the gradient groups too.
    my_dp_group, _ = new_groups(
        [global_rank(p, d, c, t) for d in range(dp)]
        for p in range(pp)
        for c in range(cp)
        for t in range(tp)
    )
    # DP x CP groups: same (pp, tp) — every replica of this rank's dense weights.
    my_dp_cp_group, _ = new_groups(
        [global_rank(p, d, c, t) for d in range(dp) for c in range(cp)]
        for p in range(pp)
        for t in range(tp)
    )
    # TP x CP groups: same (pp, dp) — every token of this rank's sequences.
    my_tp_cp_group, _ = new_groups(
        [global_rank(p, d, c, t) for c in range(cp) for t in range(tp)]
        for p in range(pp)
        for d in range(dp)
    )
    # PP groups: same (dp, cp, tp) index across pipeline stages (consecutive layers).
    my_pp_group, my_pp_ranks = new_groups(
        [global_rank(p, d, c, t) for p in range(pp)]
        for d in range(dp)
        for c in range(cp)
        for t in range(tp)
    )
    # Model-parallel groups: one dense replica, all its TP shards and PP stages.
    my_mp_group, _ = new_groups(
        [global_rank(p, d, c, t) for p in range(pp) for t in range(tp)]
        for d in range(dp)
        for c in range(cp)
    )

    # EP groups: same (pp, edp, tp), varying ep. Members share a TP index, so
    # rank 0 trades tokens with rank 2 (tp=2), not with its TP partner rank 1.
    my_ep_group, _ = new_groups(
        [expert_global_rank(p, r, e, t) for e in range(ep)]
        for p in range(pp)
        for r in range(edp)
        for t in range(tp)
    )
    # EDP groups: same (pp, ep, tp), varying edp — the ranks holding identical
    # copies of the same expert shards.
    my_edp_group, _ = new_groups(
        [expert_global_rank(p, r, e, t) for r in range(edp)]
        for p in range(pp)
        for e in range(ep)
        for t in range(tp)
    )
    # TP x EP groups: one complete copy of all experts. Members are listed
    # ep-major, tp-minor (ascending global rank), so a gather over this group
    # comes back shaped [ep, tp, ...] — the token dispatcher relies on it.
    my_tp_ep_group, _ = new_groups(
        [expert_global_rank(p, r, e, t) for e in range(ep) for t in range(tp)]
        for p in range(pp)
        for r in range(edp)
    )
    # TP x EP x PP groups: one expert replica across all its stages.
    my_tp_ep_pp_group, _ = new_groups(
        [
            expert_global_rank(p, r, e, t)
            for p in range(pp)
            for e in range(ep)
            for t in range(tp)
        ]
        for r in range(edp)
    )

    _TENSOR_MODEL_PARALLEL_GROUP = my_tp_group
    _CONTEXT_PARALLEL_GROUP = my_cp_group
    _DATA_PARALLEL_GROUP = my_dp_group
    _DATA_PARALLEL_GROUP_WITH_CP = my_dp_cp_group
    _TENSOR_AND_CONTEXT_PARALLEL_GROUP = my_tp_cp_group
    _PIPELINE_MODEL_PARALLEL_GROUP = my_pp_group
    _MODEL_PARALLEL_GROUP = my_mp_group
    _EXPERT_MODEL_PARALLEL_GROUP = my_ep_group
    _EXPERT_DATA_PARALLEL_GROUP = my_edp_group
    _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = my_tp_ep_group
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = my_tp_ep_pp_group
    _PIPELINE_GLOBAL_RANKS = my_pp_ranks
    _CONTEXT_PARALLEL_GLOBAL_RANKS = my_cp_ranks
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = tp
    _TENSOR_MODEL_PARALLEL_RANK = dist.get_rank(my_tp_group)
    _CONTEXT_PARALLEL_WORLD_SIZE = cp
    _CONTEXT_PARALLEL_RANK = dist.get_rank(my_cp_group)
    _DATA_PARALLEL_WORLD_SIZE = dp
    _DATA_PARALLEL_RANK = dist.get_rank(my_dp_group)
    _PIPELINE_MODEL_PARALLEL_WORLD_SIZE = pp
    _PIPELINE_MODEL_PARALLEL_RANK = dist.get_rank(my_pp_group)
    _EXPERT_MODEL_PARALLEL_WORLD_SIZE = ep
    _EXPERT_MODEL_PARALLEL_RANK = dist.get_rank(my_ep_group)
    _EXPERT_DATA_PARALLEL_WORLD_SIZE = edp
    _EXPERT_DATA_PARALLEL_RANK = dist.get_rank(my_edp_group)
    _SEQUENCE_PARALLEL = sequence_parallel and tp > 1

    # The two numberings must describe the same process.
    assert (
        _DATA_PARALLEL_RANK * cp + _CONTEXT_PARALLEL_RANK
        == _EXPERT_DATA_PARALLEL_RANK * ep + _EXPERT_MODEL_PARALLEL_RANK
    )


def destroy_model_parallel() -> None:
    """Reset global parallel state (does not destroy underlying process groups)."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _CONTEXT_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP_WITH_CP
    global _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    global _PIPELINE_MODEL_PARALLEL_GROUP
    global _MODEL_PARALLEL_GROUP
    global _EXPERT_MODEL_PARALLEL_GROUP
    global _EXPERT_DATA_PARALLEL_GROUP
    global _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP
    global _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP
    global _PIPELINE_GLOBAL_RANKS
    global _CONTEXT_PARALLEL_GLOBAL_RANKS
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _CONTEXT_PARALLEL_WORLD_SIZE
    global _CONTEXT_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    global _PIPELINE_MODEL_PARALLEL_RANK
    global _EXPERT_MODEL_PARALLEL_WORLD_SIZE
    global _EXPERT_MODEL_PARALLEL_RANK
    global _EXPERT_DATA_PARALLEL_WORLD_SIZE
    global _EXPERT_DATA_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    _TENSOR_MODEL_PARALLEL_GROUP = None
    _CONTEXT_PARALLEL_GROUP = None
    _DATA_PARALLEL_GROUP = None
    _DATA_PARALLEL_GROUP_WITH_CP = None
    _TENSOR_AND_CONTEXT_PARALLEL_GROUP = None
    _PIPELINE_MODEL_PARALLEL_GROUP = None
    _MODEL_PARALLEL_GROUP = None
    _EXPERT_MODEL_PARALLEL_GROUP = None
    _EXPERT_DATA_PARALLEL_GROUP = None
    _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = None
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = None
    _PIPELINE_GLOBAL_RANKS = None
    _CONTEXT_PARALLEL_GLOBAL_RANKS = None
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = None
    _TENSOR_MODEL_PARALLEL_RANK = None
    _CONTEXT_PARALLEL_WORLD_SIZE = None
    _CONTEXT_PARALLEL_RANK = None
    _DATA_PARALLEL_WORLD_SIZE = None
    _DATA_PARALLEL_RANK = None
    _PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None
    _PIPELINE_MODEL_PARALLEL_RANK = None
    _EXPERT_MODEL_PARALLEL_WORLD_SIZE = None
    _EXPERT_MODEL_PARALLEL_RANK = None
    _EXPERT_DATA_PARALLEL_WORLD_SIZE = None
    _EXPERT_DATA_PARALLEL_RANK = None
    _SEQUENCE_PARALLEL = False


def model_parallel_is_initialized() -> bool:
    return _TENSOR_MODEL_PARALLEL_GROUP is not None


def get_tensor_model_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _TENSOR_MODEL_PARALLEL_GROUP


def get_context_parallel_group() -> dist.ProcessGroup:
    """CP: the ranks holding the pieces of the same sequences, in ring order."""
    _assert_initialized()
    return _CONTEXT_PARALLEL_GROUP


def get_context_parallel_global_ranks() -> list[int]:
    """Global ranks of this CP group; index ``i`` is CP rank ``i``."""
    _assert_initialized()
    return _CONTEXT_PARALLEL_GLOBAL_RANKS


def get_data_parallel_group(with_context_parallel: bool = False) -> dist.ProcessGroup:
    """DP (the ranks reading different batches), or with CP every weight replica.

    The data loader shards over DP alone: CP ranks read the same batch and
    keep different pieces of it. Anything that treats ranks as weight
    replicas — the gradient all-reduce, the replica consistency check, the
    loss average — wants ``with_context_parallel=True``.
    """
    _assert_initialized()
    return _DATA_PARALLEL_GROUP_WITH_CP if with_context_parallel else _DATA_PARALLEL_GROUP


def get_tensor_and_context_parallel_group() -> dist.ProcessGroup:
    """TP x CP: the ranks holding the pieces of the same sequences, across TP too."""
    _assert_initialized()
    return _TENSOR_AND_CONTEXT_PARALLEL_GROUP


def get_pipeline_model_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _PIPELINE_MODEL_PARALLEL_GROUP


def get_model_parallel_group() -> dist.ProcessGroup:
    """TP x PP: the ranks that together hold one dense model replica."""
    _assert_initialized()
    return _MODEL_PARALLEL_GROUP


def get_expert_model_parallel_group() -> dist.ProcessGroup:
    """EP: the ranks that exchange tokens in the MoE all-to-all."""
    _assert_initialized()
    return _EXPERT_MODEL_PARALLEL_GROUP


def get_expert_data_parallel_group() -> dist.ProcessGroup:
    """EDP: the ranks holding identical copies of this rank's experts."""
    _assert_initialized()
    return _EXPERT_DATA_PARALLEL_GROUP


def get_expert_tensor_and_model_parallel_group() -> dist.ProcessGroup:
    """TP x EP: one complete copy of every expert, ordered ep-major, tp-minor."""
    _assert_initialized()
    return _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP


def get_expert_tensor_model_pipeline_parallel_group() -> dist.ProcessGroup:
    """TP x EP x PP: the ranks that together hold one expert replica."""
    _assert_initialized()
    return _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP


def get_tensor_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _TENSOR_MODEL_PARALLEL_WORLD_SIZE


def get_tensor_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _TENSOR_MODEL_PARALLEL_RANK


def get_context_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _CONTEXT_PARALLEL_WORLD_SIZE


def get_context_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _CONTEXT_PARALLEL_RANK


def get_tensor_and_context_parallel_world_size() -> int:
    return get_tensor_model_parallel_world_size() * get_context_parallel_world_size()


def get_data_parallel_world_size(with_context_parallel: bool = False) -> int:
    if not model_parallel_is_initialized():
        return 1
    if with_context_parallel:
        return _DATA_PARALLEL_WORLD_SIZE * _CONTEXT_PARALLEL_WORLD_SIZE
    return _DATA_PARALLEL_WORLD_SIZE


def get_data_parallel_rank(with_context_parallel: bool = False) -> int:
    """This rank's index in DP, or in DP x CP (``dp * cp_size + cp``)."""
    if not model_parallel_is_initialized():
        return 0
    if with_context_parallel:
        return _DATA_PARALLEL_RANK * _CONTEXT_PARALLEL_WORLD_SIZE + _CONTEXT_PARALLEL_RANK
    return _DATA_PARALLEL_RANK


def get_expert_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _EXPERT_MODEL_PARALLEL_WORLD_SIZE


def get_expert_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _EXPERT_MODEL_PARALLEL_RANK


def get_expert_data_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _EXPERT_DATA_PARALLEL_WORLD_SIZE


def get_expert_data_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _EXPERT_DATA_PARALLEL_RANK


def get_pipeline_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _PIPELINE_MODEL_PARALLEL_WORLD_SIZE


def get_pipeline_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _PIPELINE_MODEL_PARALLEL_RANK


def is_pipeline_first_stage() -> bool:
    """True on the stage that owns the embedding (consumes input_ids)."""
    return get_pipeline_model_parallel_rank() == 0


def is_pipeline_last_stage() -> bool:
    """True on the stage that owns the LM head (produces logits / loss)."""
    return get_pipeline_model_parallel_rank() == get_pipeline_model_parallel_world_size() - 1


def get_pipeline_model_parallel_next_rank() -> int:
    """Global rank of the stage that follows us (receives our forward output)."""
    _assert_initialized()
    pp_rank = get_pipeline_model_parallel_rank()
    pp_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(pp_rank + 1) % pp_size]


def get_pipeline_model_parallel_prev_rank() -> int:
    """Global rank of the stage that precedes us (sends us its forward output)."""
    _assert_initialized()
    pp_rank = get_pipeline_model_parallel_rank()
    pp_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(pp_rank - 1) % pp_size]


def get_pipeline_model_parallel_last_rank() -> int:
    """Global rank of the last stage in this process's pipeline."""
    _assert_initialized()
    return _PIPELINE_GLOBAL_RANKS[-1]


def get_sequence_parallel_world_size() -> int:
    """Sequence parallel uses the TP group to shard the sequence dimension."""
    return get_tensor_model_parallel_world_size()


def get_sequence_parallel_rank() -> int:
    return get_tensor_model_parallel_rank()


def sequence_parallel_is_enabled() -> bool:
    return _SEQUENCE_PARALLEL


def _assert_initialized() -> None:
    if not model_parallel_is_initialized():
        raise RuntimeError(
            "Model parallel groups are not initialized. "
            "Call initialize_model_parallel() first."
        )
