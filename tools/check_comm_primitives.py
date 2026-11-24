"""Check the expert-parallel collectives against a reference, forward and backward.

``all_to_all``, ``gather_along_first_dim`` and ``reduce_scatter_along_first_dim``
(``model/mappings.py``) move rows with *uneven*, routing-dependent split sizes,
and each one's backward is supposed to be the other direction of the same
exchange. A mistake in either shows up as wrong numbers, not as an error, so
this script checks both against an independent reference:

* every rank builds the same split-size table from a shared seed (zeros
  included, plus a case where one rank sends nothing at all);
* each rank's inputs and output gradients are collected with
  ``all_gather_object`` — a pickling path that shares no code with the
  functions under test — and the expected output and input gradient are cut
  out of them by plain slicing;
* values are small integers, so every sum is exact and comparisons use
  ``torch.equal`` in both fp32 and bf16.

It finishes with the dispatcher's own round trip — all-to-all over EP,
all-gather over TP, reduce-scatter over TP, all-to-all back — which must
return ``TP * x`` and, in backward, ``TP * grad``.

On GPUs (NCCL), e.g. the layout of the Megatron doc's running example::

    torchrun --standalone --nproc-per-node 4 -m tools.check_comm_primitives \
        --tensor-model-parallel-size 2 --expert-model-parallel-size 2

Without GPUs it falls back to gloo on CPU. gloo has no reduce-scatter — which
is also the all-gather's backward — so only the all-to-all runs there and the
rest is reported as skipped.
"""

from __future__ import annotations

import argparse
import os
import traceback

import torch
import torch.distributed as dist

from model import parallel_state as mpu
from model.mappings import (
    all_to_all,
    gather_along_first_dim,
    reduce_scatter_along_first_dim,
)

WIDTH = 8


# --------------------------------------------------------------------------- #
# Test data: identical tables on every rank, distinct values per rank
# --------------------------------------------------------------------------- #
def _split_table(case: str, n: int, seed: int) -> list[list[int]]:
    """``table[s][d]``: rows group rank ``s`` sends to group rank ``d``."""
    if case == "equal":
        return [[3] * n for _ in range(n)]
    g = torch.Generator().manual_seed(seed)
    table = torch.randint(0, 6, (n, n), generator=g)
    table[0, n - 1] = 0  # some pair exchanges nothing
    if case == "silent-rank":
        table[n - 1, :] = 0  # one rank sends nothing at all ...
        table[:, n - 1] = 0  # ... and receives nothing
    return table.tolist()


def _sizes(case: str, n: int, seed: int) -> list[int]:
    """Rows per group rank for the all-gather / reduce-scatter."""
    if case == "equal":
        return [3] * n
    g = torch.Generator().manual_seed(seed)
    sizes = torch.randint(1, 6, (n,), generator=g)
    sizes[0] = 0
    if case == "silent-rank":
        sizes[:] = 0
        sizes[n - 1] = 4
    return sizes.tolist()


def _values(rows: int, one_d: bool, dtype, device, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    shape = (rows,) if one_d else (rows, WIDTH)
    return torch.randint(-3, 4, shape, generator=g).to(dtype=dtype, device=device)


def _gather_objects(t: torch.Tensor, group) -> list[torch.Tensor]:
    out = [None] * group.size()
    dist.all_gather_object(out, t.detach().cpu(), group=group)
    return out


# --------------------------------------------------------------------------- #
# The checks. Each returns (got, expected) pairs; the caller compares them.
# --------------------------------------------------------------------------- #
def _check_all_to_all(group, case, one_d, dtype, device, seed):
    n, me = group.size(), group.rank()
    table = _split_table(case, n, seed)
    send = table[me]
    recv = [table[s][me] for s in range(n)]
    equal = case == "equal"

    x = _values(sum(send), one_d, dtype, device, seed + 101 * me).requires_grad_(True)
    out = all_to_all(group, x, None if equal else recv, None if equal else send)
    grad = _values(out.shape[0], one_d, dtype, device, seed + 7 + 101 * me)
    out.backward(grad)

    # Forward: from every source s, the rows s addressed to me.
    xs = _gather_objects(x, group)
    want_out = torch.cat(
        [xs[s][sum(table[s][:me]) : sum(table[s][: me + 1])] for s in range(n)]
    )
    # Backward: my rows went to every d, where they sit after the rows that
    # lower-numbered sources sent to d.
    gs = _gather_objects(grad, group)
    want_grad = torch.cat(
        [
            gs[d][sum(table[s][d] for s in range(me)) :][: table[me][d]]
            for d in range(n)
        ]
    )
    return [("output", out, want_out), ("input grad", x.grad, want_grad)]


def _check_all_gather(group, case, one_d, dtype, device, seed):
    n, me = group.size(), group.rank()
    sizes = _sizes(case, n, seed)
    offset = sum(sizes[:me])

    x = _values(sizes[me], one_d, dtype, device, seed + 101 * me).requires_grad_(True)
    out = gather_along_first_dim(x, group, None if case == "equal" else sizes)
    grad = _values(out.shape[0], one_d, dtype, device, seed + 7 + 101 * me)
    out.backward(grad)

    want_out = torch.cat(_gather_objects(x, group))
    # Backward is a reduce-scatter: every rank's gradient for my rows, summed.
    gs = _gather_objects(grad, group)
    want_grad = sum(g[offset : offset + sizes[me]] for g in gs)
    return [("output", out, want_out), ("input grad", x.grad, want_grad)]


def _check_reduce_scatter(group, case, one_d, dtype, device, seed):
    n, me = group.size(), group.rank()
    sizes = _sizes(case, n, seed)
    offset = sum(sizes[:me])

    x = _values(sum(sizes), one_d, dtype, device, seed + 101 * me).requires_grad_(True)
    out = reduce_scatter_along_first_dim(x, group, None if case == "equal" else sizes)
    grad = _values(out.shape[0], one_d, dtype, device, seed + 7 + 101 * me)
    out.backward(grad)

    xs = _gather_objects(x, group)
    want_out = sum(t[offset : offset + sizes[me]] for t in xs)
    # Backward is an all-gather: every rank's gradient, concatenated.
    want_grad = torch.cat(_gather_objects(grad, group))
    return [("output", out, want_out), ("input grad", x.grad, want_grad)]


def _check_round_trip(ep_group, tp_group, case, one_d, dtype, device, seed):
    """all-to-all(EP) -> all-gather(TP) -> reduce-scatter(TP) -> all-to-all back.

    The all-gather hands every TP rank the same rows and the reduce-scatter
    sums ``tp`` identical copies, so the trip multiplies by ``tp`` — in forward
    and, by the same argument, in backward.
    """
    n, me = ep_group.size(), ep_group.rank()
    tp = tp_group.size()
    # Each TP rank routes its own tokens, so each gets its own table.
    table = _split_table(case, n, seed + 1000 * mpu.get_tensor_model_parallel_rank())
    send = table[me]
    recv = [table[s][me] for s in range(n)]

    x = _values(sum(send), one_d, dtype, device, seed + 101 * dist.get_rank()).requires_grad_(True)
    h = all_to_all(ep_group, x, recv, send)
    tp_sizes = [int(t) for t in _gather_objects(torch.tensor(h.shape[0]), tp_group)]
    h = gather_along_first_dim(h, tp_group, tp_sizes)
    h = reduce_scatter_along_first_dim(h, tp_group, tp_sizes)
    out = all_to_all(ep_group, h, send, recv)
    grad = _values(out.shape[0], one_d, dtype, device, seed + 7 + 101 * dist.get_rank())
    out.backward(grad)
    return [("output", out, tp * x.detach()), ("input grad", x.grad, tp * grad)]


def _check_bad_sizes(group, device):
    """Locally wrong sizes must raise before any collective is posted."""
    n, rows = group.size(), 4
    x = torch.zeros(rows, WIDTH, device=device)
    # Each list is wrong by construction (one row too many), never by accident.
    too_many = [rows + 1] + [0] * (n - 1)
    cases = [
        ("send sizes do not sum to the rows", lambda: all_to_all(group, x, too_many, too_many)),
        ("wrong number of sizes", lambda: gather_along_first_dim(x, group, [rows] * (n + 1))),
        ("my share does not match my rows", lambda: gather_along_first_dim(x, group, [rows + 1] * n)),
        ("sizes do not sum to the rows", lambda: reduce_scatter_along_first_dim(x, group, too_many)),
    ]
    results = []
    for name, call in cases:
        try:
            call()
            results.append((name, False))
        except ValueError:
            results.append((name, True))
    return results


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--expert-model-parallel-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        device, backend = torch.device("cuda"), "nccl"
    else:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        device, backend = torch.device("cpu"), "gloo"
    dist.init_process_group(backend=backend)
    mpu.initialize_model_parallel(
        args.tensor_model_parallel_size,
        expert_model_parallel_size=args.expert_model_parallel_size,
    )
    rank = dist.get_rank()

    groups = {
        "world": dist.group.WORLD,
        "ep": mpu.get_expert_model_parallel_group(),
        "tp": mpu.get_tensor_model_parallel_group(),
    }
    checks = {
        "all-to-all": _check_all_to_all,
        "all-gather": _check_all_gather,
        "reduce-scatter": _check_reduce_scatter,
    }
    dtypes = [torch.float32, torch.bfloat16]
    cases = ["uneven", "silent-rank", "equal"]

    lines: list[str] = []
    failures = 0

    def record(label, pairs_or_exc):
        nonlocal failures
        if isinstance(pairs_or_exc, str):
            lines.append(f"[skip] {label}: {pairs_or_exc}")
            return
        bad = [name for name, got, want in pairs_or_exc if not torch.equal(got.detach().cpu(), want.detach().cpu())]
        failures += bool(bad)
        lines.append(f"[{'FAIL' if bad else 'ok'}] {label}" + (f"  ({', '.join(bad)} differ)" if bad else ""))

    def run(label, fn, *fn_args):
        record(label, fn(*fn_args))

    def gloo_cannot(check_name: str, case: str) -> str | None:
        """gloo has no reduce-scatter, which is also the all-gather's backward."""
        if backend == "gloo" and check_name != "all-to-all":
            return "gloo has no reduce-scatter"
        return None

    seed = args.seed
    for check_name, check in checks.items():
        for group_name, group in groups.items():
            if group.size() == 1:
                continue
            for case in cases:
                for dtype in dtypes:
                    for one_d in (False, True):
                        seed += 1
                        label = (
                            f"{check_name:<14} group={group_name}({group.size()}) "
                            f"{case:<11} {str(dtype).split('.')[-1]:<8} {'1-D' if one_d else '2-D'}"
                        )
                        skip = gloo_cannot(check_name, case)
                        if skip:
                            record(label, skip)
                        else:
                            run(label, check, group, case, one_d, dtype, device, seed)

    ep_group, tp_group = groups["ep"], groups["tp"]
    for case in ("uneven", "silent-rank"):
        for dtype in dtypes:
            seed += 1
            label = (
                f"{'round trip':<14} ep({ep_group.size()}) x tp({tp_group.size()}) "
                f"{case:<11} {str(dtype).split('.')[-1]}"
            )
            skip = gloo_cannot("round trip", case)
            if skip:
                record(label, skip)
            else:
                run(label, _check_round_trip, ep_group, tp_group, case, False, dtype, device, seed)

    for name, ok in _check_bad_sizes(dist.group.WORLD, device):
        failures += not ok
        lines.append(f"[{'ok' if ok else 'FAIL'}] rejects bad sizes: {name}")

    # Every rank checked its own share; rank 0 prints the union.
    all_lines = [None] * dist.get_world_size()
    dist.all_gather_object(all_lines, (failures, lines))
    if rank == 0:
        print(
            f"backend={backend} world={dist.get_world_size()} "
            f"tp={mpu.get_tensor_model_parallel_world_size()} "
            f"ep={mpu.get_expert_model_parallel_world_size()}\n"
        )
        for i, line in enumerate(lines):
            worst = next((r_lines[i] for _, r_lines in all_lines if "FAIL" in r_lines[i]), line)
            print(worst)
        total = sum(f for f, _ in all_lines)
        print(f"\n{'PASS' if total == 0 else f'FAIL ({total} rank-checks failed)'}")

    total_failures = sum(f for f, _ in all_lines)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    raise SystemExit(0 if total_failures == 0 else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
