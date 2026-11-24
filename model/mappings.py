"""Collective communication helpers for tensor, sequence and expert parallelism.

Adapted from ``megatron/core/tensor_parallel/mappings.py``. Autograd
functions encode the forward/backward communication pattern so backward
passes stay consistent without hand-written grad hooks.

Tensor layout in this codebase is ``(batch, seq, hidden)``. Sequence-parallel
ops transpose to ``(seq, batch, hidden)`` internally because Megatron splits
along the first dimension. The expert-parallel ops (``all_to_all``,
``gather_along_first_dim``, ``reduce_scatter_along_first_dim``) work on flat
``(rows, ...)`` tensors and take uneven split sizes.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import parallel_state as mpu


def _get_tp_group(group):
    if group is not None:
        return group
    if mpu.model_parallel_is_initialized():
        return mpu.get_tensor_model_parallel_group()
    return None


def _divide(n: int, m: int) -> int:
    if n % m != 0:
        raise ValueError(f"{n} is not divisible by {m}")
    return n // m


def split_tensor_along_last_dim(
    tensor: torch.Tensor, num_partitions: int
) -> tuple[torch.Tensor, ...]:
    last_dim_size = _divide(tensor.size(-1), num_partitions)
    return tuple(tensor.split(last_dim_size, dim=-1))


def _reduce(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    dist.all_reduce(input_, group=group)
    return input_


def _split_along_last_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    parts = split_tensor_along_last_dim(input_, group.size())
    return parts[group.rank()].contiguous()


def _gather_along_last_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    world_size = group.size()
    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size
    output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
    dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    chunks = output.chunk(world_size, dim=0)
    return torch.cat(chunks, dim=-1).contiguous()


def _split_along_first_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    dim_size = input_.size(0)
    local_size = _divide(dim_size, group.size())
    start = group.rank() * local_size
    return input_[start : start + local_size].contiguous()


def _check_split_sizes(
    split_sizes: list[int], group: dist.ProcessGroup, what: str, **expect: int
) -> None:
    """Validate uneven split sizes on the host, before any collective runs.

    A wrong split size does not fail cleanly: NCCL either hangs (ranks
    disagree on how much to move) or writes past a buffer. Checking the
    sizes this rank can verify locally turns both into a readable error.
    """
    if len(split_sizes) != group.size():
        raise ValueError(
            f"{what}: {len(split_sizes)} split sizes for a group of {group.size()} ranks"
        )
    if any(size < 0 for size in split_sizes):
        raise ValueError(f"{what}: negative split size in {split_sizes}")
    for name, value in expect.items():
        if name == "total" and sum(split_sizes) != value:
            raise ValueError(f"{what}: split sizes {split_sizes} sum to {sum(split_sizes)}, expected {value}")
        if name == "mine" and split_sizes[group.rank()] != value:
            raise ValueError(
                f"{what}: split sizes {split_sizes} give this rank (group rank "
                f"{group.rank()}) {split_sizes[group.rank()]} rows, but it holds {value}"
            )


def _gather_along_first_dim(
    input_: torch.Tensor,
    group: dist.ProcessGroup,
    output_split_sizes: list[int] | None = None,
) -> torch.Tensor:
    """All-gather along dim 0; ``output_split_sizes[r]`` rows come from group rank ``r``.

    ``None`` means every rank contributes the same number of rows.
    """
    if group.size() == 1:
        return input_
    world_size = group.size()
    dim_size = list(input_.size())
    if output_split_sizes is None:
        dim_size[0] = dim_size[0] * world_size
        output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
        dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    else:
        _check_split_sizes(output_split_sizes, group, "all-gather", mine=input_.size(0))
        dim_size[0] = sum(output_split_sizes)
        output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
        # Slices of a contiguous tensor along dim 0 are contiguous, so NCCL can
        # write each rank's rows straight into place.
        output_tensor_list = list(torch.split(output, output_split_sizes, dim=0))
        dist.all_gather(output_tensor_list, input_.contiguous(), group=group)
    return output


def _reduce_scatter_along_first_dim(
    input_: torch.Tensor,
    group: dist.ProcessGroup,
    input_split_sizes: list[int] | None = None,
) -> torch.Tensor:
    """Sum across the group, then keep ``input_split_sizes[rank]`` rows on each rank.

    ``None`` means every rank keeps the same number of rows.
    """
    if group.size() == 1:
        return input_
    if input_split_sizes is None:
        dim_size = list(input_.size())
        assert dim_size[0] % group.size() == 0
        dim_size[0] = dim_size[0] // group.size()
        output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
        dist.reduce_scatter_tensor(output, input_.contiguous(), group=group)
    else:
        _check_split_sizes(input_split_sizes, group, "reduce-scatter", total=input_.size(0))
        input_tensor_list = list(torch.split(input_.contiguous(), input_split_sizes, dim=0))
        output = torch.empty_like(input_tensor_list[group.rank()])
        dist.reduce_scatter(output, input_tensor_list, group=group)
    return output


def _to_seq_first(x: torch.Tensor) -> torch.Tensor:
    """(batch, seq, hidden) -> (seq, batch, hidden)."""
    return x.transpose(0, 1).contiguous()


def _from_seq_first(x: torch.Tensor) -> torch.Tensor:
    """(seq, batch, hidden) -> (batch, seq, hidden)."""
    return x.transpose(0, 1).contiguous()


class _CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output, ctx.group), None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        return _reduce(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _ScatterToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _split_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_last_dim(grad_output, ctx.group), None


class _GatherFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _gather_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _split_along_last_dim(grad_output, ctx.group), None


class _ScatterToSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _from_seq_first(_split_along_first_dim(_to_seq_first(input_), group))

    @staticmethod
    def backward(ctx, grad_output):
        gathered = _from_seq_first(
            _gather_along_first_dim(_to_seq_first(grad_output), ctx.group)
        )
        return gathered, None


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, tensor_parallel_output_grad: bool):
        ctx.group = group
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        return _from_seq_first(
            _gather_along_first_dim(_to_seq_first(input_), group)
        )

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.tensor_parallel_output_grad:
            scattered = _from_seq_first(
                _reduce_scatter_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        else:
            scattered = _from_seq_first(
                _split_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        return scattered, None, None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _from_seq_first(
            _reduce_scatter_along_first_dim(_to_seq_first(input_), group)
        )

    @staticmethod
    def backward(ctx, grad_output):
        gathered = _from_seq_first(
            _gather_along_first_dim(_to_seq_first(grad_output), ctx.group)
        )
        return gathered, None


# --------------------------------------------------------------------------- #
# Expert-parallel token movement.
#
# The all-to-all dispatcher moves *rows* — one (token, chosen expert) pair
# each — so these work on a plain (rows, ...) tensor along dim 0, with none of
# the (batch, seq) transposes above, and take uneven split sizes because how
# many rows go where depends on the routing. Each forward's backward is its
# transpose, so gradients retrace exactly the path the rows took:
#
#   all-to-all (out = A, in = B)   <->  all-to-all (out = B, in = A)
#   all-gather-v (sizes S)         <->  reduce-scatter-v (sizes S)
#
# The reduce in a reduce-scatter is what completes a tensor-parallel matmul:
# in backward, the all-gather's transpose sums the partial input gradients of
# the column-parallel fc1 across the TP group, so the experts must not
# all-reduce them themselves.
# --------------------------------------------------------------------------- #
class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input_, output_split_sizes, input_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        if group.size() == 1:
            return input_
        if (output_split_sizes is None) != (input_split_sizes is None):
            raise ValueError("all-to-all: pass both split-size lists or neither")
        input_ = input_.contiguous()
        if output_split_sizes is None:
            output = torch.empty_like(input_)
        else:
            _check_split_sizes(input_split_sizes, group, "all-to-all send", total=input_.size(0))
            _check_split_sizes(output_split_sizes, group, "all-to-all receive")
            me = group.rank()
            if input_split_sizes[me] != output_split_sizes[me]:
                raise ValueError(
                    f"all-to-all: this rank sends itself {input_split_sizes[me]} rows "
                    f"but expects to receive {output_split_sizes[me]} from itself"
                )
            output = input_.new_empty([sum(output_split_sizes)] + list(input_.size()[1:]))
        dist.all_to_all_single(
            output,
            input_,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # Every row goes back where it came from: same exchange, sizes swapped.
        grad_input = _AllToAll.apply(
            ctx.group, grad_output, ctx.input_split_sizes, ctx.output_split_sizes
        )
        return None, grad_input, None, None


class _AllGatherAlongFirstDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, output_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        return _gather_along_first_dim(input_, group, output_split_sizes)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = _reduce_scatter_along_first_dim(
            grad_output, ctx.group, ctx.output_split_sizes
        )
        return grad_input, None, None


class _ReduceScatterAlongFirstDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, input_split_sizes):
        ctx.group = group
        ctx.input_split_sizes = input_split_sizes
        return _reduce_scatter_along_first_dim(input_, group, input_split_sizes)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = _gather_along_first_dim(grad_output, ctx.group, ctx.input_split_sizes)
        return grad_input, None, None


def copy_to_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _CopyToModelParallelRegion.apply(input_, group)


def reduce_from_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ReduceFromModelParallelRegion.apply(input_, group)


def scatter_to_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ScatterToModelParallelRegion.apply(input_, group)


def gather_from_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _GatherFromModelParallelRegion.apply(input_, group)


def scatter_to_sequence_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ScatterToSequenceParallelRegion.apply(input_, group)


def gather_from_sequence_parallel_region(
    input_,
    tensor_parallel_output_grad: bool = True,
    group=None,
):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _GatherFromSequenceParallelRegion.apply(
        input_, group, tensor_parallel_output_grad
    )


def reduce_scatter_to_sequence_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ReduceScatterToSequenceParallelRegion.apply(input_, group)


def all_to_all(group, input_, output_split_sizes=None, input_split_sizes=None):
    """Exchange rows across ``group``: send ``input_split_sizes[r]`` rows to rank ``r``.

    Rows received from rank ``r`` (``output_split_sizes[r]`` of them) land in
    rank order. ``None`` for both means equal splits. Backward is the same
    exchange with the sizes swapped. (Megatron's ``all_to_all``.)
    """
    if group is None or group.size() == 1:
        return input_
    return _AllToAll.apply(group, input_, output_split_sizes, input_split_sizes)


def gather_along_first_dim(input_, group, output_split_sizes=None):
    """All-gather rows along dim 0; backward reduce-scatters with the same sizes.

    Megatron's ``gather_from_sequence_parallel_region(..., output_split_sizes)``,
    minus the (batch, seq) transposes this codebase's SP helper does.
    """
    if group is None or group.size() == 1:
        return input_
    return _AllGatherAlongFirstDim.apply(input_, group, output_split_sizes)


def reduce_scatter_along_first_dim(input_, group, input_split_sizes=None):
    """Sum rows across ``group`` and keep this rank's share; backward all-gathers.

    Megatron's ``reduce_scatter_to_sequence_parallel_region(..., input_split_sizes)``,
    minus the (batch, seq) transposes.
    """
    if group is None or group.size() == 1:
        return input_
    return _ReduceScatterAlongFirstDim.apply(input_, group, input_split_sizes)
