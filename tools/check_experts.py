"""Check the experts the all-to-all dispatcher will drive against chapter 6's.

Phase 3 changes the experts in three ways when ``moe_token_dispatcher_type`` is
``"alltoall"``: each rank holds only its ``E / EP`` local experts, the experts
skip their own TP communication, and the router probability is applied before
``fc2``. This script builds both versions in one process and compares them:

1. **Reference.** Groups with EP = 1, the all-gather experts (all ``E``, with
   their TP all-reduces), the probability applied afterwards as ``combine``
   does: ``prob · experts(x)``.
2. **Under test.** The groups are rebuilt with EP = N and the all-to-all
   experts are built from the same seed. Each rank feeds its local experts
   the rows routed to them, with their probabilities, and sums the partial
   outputs over TP itself (in a real run the dispatcher's reduce-scatter
   does that).

Checked on every rank:

* **init** — the local experts are bit-identical to the matching slice of the
  reference bank, and building them left the default and TP RNG streams
  exactly where the reference build did (so every parameter built after the
  experts is unchanged too, even though the all-to-all experts drop their
  ``fc2`` bias);
* **forward / backward** — output, input gradient, probability gradient and
  every parameter gradient match the reference slice. The input and
  probability gradients are partial sums over TP under explicit
  communication, so they are summed over TP before the comparison;
* **tags** — every expert parameter has ``allreduce = False``;
* **expert RNG stream** — same draws across EDP replicas, different across
  EP and TP ranks.

Both expert implementations are run, in fp32 and, for grouped GEMM, also in
bf16 (the ``grouped_mm`` kernels). Two routings are used: an uneven one with
empty experts, and one in which every expert of the last EP rank is empty, so
that rank runs on zero rows.

::

    torchrun --standalone --nproc-per-node 4 -m tools.check_experts \\
        --tensor-model-parallel-size 2 --expert-model-parallel-size 2
"""

from __future__ import annotations

import argparse
import os
import traceback

# NGC containers force TF32 for fp32 matmuls, whatever torch.backends says.
# The fp32 comparison needs real fp32: the two paths round in different places
# (prob · fc2(h) vs fc2(prob · h)), which TF32 amplifies to ~1e-3.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch
import torch.distributed as dist

from model import parallel_state as mpu
from model.config import TransformerConfig
from model.mappings import reduce_from_tensor_model_parallel_region
from model.moe.experts import Experts, GroupedExperts
from model.random import expert_parallel_rng, model_parallel_manual_seed, tensor_model_parallel_rng

NUM_EXPERTS = 8
NUM_ROWS = 96
D_MODEL = 64
D_FF = 128
TOLERANCE = {torch.float32: 1e-5, torch.bfloat16: 3e-2}
PARAM_NAMES = ("fc1.weight", "fc1.bias", "fc2.weight")


def _config(args, dispatcher: str, ep: int, fc2_bias: bool, grouped: bool) -> TransformerConfig:
    return TransformerConfig(
        d_model=D_MODEL,
        num_heads=4,
        d_ff=D_FF,
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        sequence_parallel=args.tensor_model_parallel_size > 1,
        expert_model_parallel_size=ep,
        num_moe_experts=NUM_EXPERTS,
        moe_token_dispatcher_type=dispatcher,
        moe_expert_fc2_bias=fc2_bias,
        moe_grouped_gemm=grouped,
    )


def _build(config: TransformerConfig, seed: int, device):
    """Build an expert bank, then fingerprint where the RNG streams ended up."""
    model_parallel_manual_seed(seed)
    bank = (GroupedExperts if config.moe_grouped_gemm else Experts)(config)
    default_after = torch.rand(8)
    with tensor_model_parallel_rng():
        tp_after = torch.rand(8)
    return bank.to(device), (default_after, tp_after)


def _per_expert(bank, what: str) -> list[dict[str, torch.Tensor]]:
    """``[{param name: tensor}]`` per local expert; ``what`` is "data" or "grad"."""
    if isinstance(bank, GroupedExperts):
        stacked = {"fc1.weight": bank.fc1_weight, "fc1.bias": bank.fc1_bias, "fc2.weight": bank.fc2_weight}
        return [
            {name: getattr(p, what)[i].detach().float().cpu() for name, p in stacked.items()}
            for i in range(bank.num_local_experts)
        ]
    return [
        {name: getattr(e.get_parameter(name), what).detach().float().cpu() for name in PARAM_NAMES}
        for e in bank.local_experts
    ]


def _counts(case: str, ep: int) -> list[int]:
    """Rows per global expert, summing to NUM_ROWS. Sorted by expert, like the dispatcher's output."""
    g = torch.Generator().manual_seed(11)
    weights = torch.rand(NUM_EXPERTS, generator=g)
    weights[1] = 0  # an empty expert
    if case == "idle-rank":
        per_rank = NUM_EXPERTS // ep
        weights[NUM_EXPERTS - per_rank :] = 0  # the last EP rank gets nothing
    counts = (weights / weights.sum() * NUM_ROWS).long()
    counts[int(weights.argmax())] += NUM_ROWS - int(counts.sum())
    return counts.tolist()


def _inputs(device):
    """Tokens, probabilities and output gradient: identical on every rank."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(NUM_ROWS, D_MODEL, generator=g)
    probs = torch.rand(NUM_ROWS, generator=g)
    grad = torch.randn(NUM_ROWS, D_MODEL, generator=g)
    return x.to(device), probs.to(device), grad.to(device)


def _run(bank, x, probs, grad, counts, dtype, explicit: bool):
    """One forward and backward. Returns output, input/probability grads."""
    x = x.clone().requires_grad_(True)
    probs = probs.clone().requires_grad_(True)
    counts = torch.tensor(counts, device=x.device)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not torch.float32):
        if explicit:
            out = bank(x, counts, probs)
            # Stands in for the dispatcher's reduce-scatter: sums the partial
            # outputs, and its backward hands every TP rank the full gradient.
            out = reduce_from_tensor_model_parallel_region(out.float())
        else:
            out = bank(x, counts).float() * probs.unsqueeze(-1)
    out.backward(grad)
    return out.detach(), x.grad, probs.grad


def _rel_err(got: torch.Tensor | None, want: torch.Tensor) -> float:
    if got is None:  # e.g. no gradient reached the input at all
        return float("inf")
    if want.numel() == 0:
        return 0.0 if got.numel() == 0 else float("inf")
    if got.shape != want.shape:
        return float("inf")
    return float((got.float() - want.float()).abs().max() / want.float().abs().max().clamp_min(1e-12))


def _sum_over_tp(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    t = t.clone()
    if mpu.get_tensor_model_parallel_world_size() > 1:
        dist.all_reduce(t, group=mpu.get_tensor_model_parallel_group())
    return t


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--expert-model-parallel-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    tp, ep = args.tensor_model_parallel_size, args.expert_model_parallel_size

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    dist.init_process_group(backend="nccl")

    lines: list[str] = []
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        lines.append(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))

    runs = [("sequential", False, torch.float32), ("grouped", True, torch.float32), ("grouped", True, torch.bfloat16)]
    cases = ("uneven", "idle-rank") if ep > 1 else ("uneven",)
    x, probs, grad = _inputs(device)

    # --- 1. Reference: EP = 1, all-gather experts ------------------------- #
    mpu.initialize_model_parallel(tp, expert_model_parallel_size=1, sequence_parallel=tp > 1)
    refs = {}
    for impl, grouped, dtype in runs:
        # With its fc2 bias, as chapter 6 builds it, for the RNG comparison;
        # zeroed afterwards, since the all-to-all experts have none.
        bank, rng_after = _build(_config(args, "allgather", 1, True, grouped), args.seed, device)
        weights = _per_expert(bank, "data")
        with torch.no_grad():
            for b in [bank.fc2_bias] if grouped else [e.fc2.bias for e in bank.local_experts]:
                b.zero_()
        results = {}
        for case in cases:
            bank.zero_grad(set_to_none=True)
            results[case] = (_run(bank, x, probs, grad, _counts(case, ep), dtype, explicit=False), _per_expert(bank, "grad"))
        refs[(impl, dtype)] = (weights, rng_after, results)
    mpu.destroy_model_parallel()

    # --- 2. Under test: EP = N, all-to-all experts ------------------------ #
    mpu.initialize_model_parallel(tp, expert_model_parallel_size=ep, sequence_parallel=tp > 1)
    for impl, grouped, dtype in runs:
        name = f"{impl:<10} {str(dtype).split('.')[-1]:<8}"
        ref_weights, ref_rng, ref_results = refs[(impl, dtype)]
        bank, rng_after = _build(_config(args, "alltoall", ep, False, grouped), args.seed, device)
        local = bank.local_expert_indices

        same = all(
            torch.equal(got[k], ref_weights[g][k])
            for got, g in zip(_per_expert(bank, "data"), local)
            for k in PARAM_NAMES
        )
        check(f"{name} init: experts {local.start}-{local.stop - 1} equal the EP=1 slice", same)
        check(
            f"{name} init: default and TP RNG streams end where EP=1 left them",
            all(torch.equal(a, b) for a, b in zip(rng_after, ref_rng)),
        )
        check(f"{name} tags: every expert param has allreduce=False",
              all(getattr(p, "allreduce", True) is False for p in bank.parameters()))

        for case in cases:
            counts = _counts(case, ep)
            start, stop = sum(counts[: local.start]), sum(counts[: local.stop])
            local_counts = counts[local.start : local.stop]
            bank.zero_grad(set_to_none=True)
            out, x_grad, p_grad = _run(
                bank, x[start:stop], probs[start:stop], grad[start:stop], local_counts, dtype, explicit=True
            )
            (ref_out, ref_x_grad, ref_p_grad), ref_grads = ref_results[case]
            errors = {
                "output": _rel_err(out, ref_out[start:stop]),
                "input grad": _rel_err(_sum_over_tp(x_grad), ref_x_grad[start:stop]),
                "prob grad": _rel_err(_sum_over_tp(p_grad), ref_p_grad[start:stop]),
            }
            for got, g in zip(_per_expert(bank, "grad"), local):
                for k in PARAM_NAMES:
                    errors[f"d{k}"] = max(errors.get(f"d{k}", 0.0), _rel_err(got[k], ref_grads[g][k]))
            worst = max(errors, key=errors.get)
            tol = TOLERANCE[dtype]
            check(
                f"{name} {case:<9} rows {start}-{stop}: output and all grads match",
                errors[worst] <= tol,
                f"(max rel err {errors[worst]:.1e} in {worst}, tol {tol:.0e})",
            )

        try:
            bank(x[:0], torch.zeros(len(local) + 1, dtype=torch.long, device=device))
            check(f"{name} rejects tokens_per_expert of the wrong length", False)
        except ValueError:
            check(f"{name} rejects tokens_per_expert of the wrong length", True)

    # --- 3. The expert RNG stream ----------------------------------------- #
    model_parallel_manual_seed(args.seed)
    with expert_parallel_rng():
        draw = torch.rand(4)
    draws = [None] * dist.get_world_size()
    dist.all_gather_object(draws, (mpu.get_expert_model_parallel_rank(), mpu.get_tensor_model_parallel_rank(), draw))
    by_slot = {}
    for ep_rank, tp_rank, d in draws:
        by_slot.setdefault((ep_rank, tp_rank), []).append(d)
    check("expert RNG: identical across EDP replicas",
          all(torch.equal(d, ds[0]) for ds in by_slot.values() for d in ds))
    firsts = [ds[0] for ds in by_slot.values()]
    check("expert RNG: different across EP and TP ranks",
          all(not torch.equal(a, b) for i, a in enumerate(firsts) for b in firsts[i + 1 :]))

    # Every rank checked its own experts, so rank 0 prints every rank's lines.
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (failures, lines))
    total = sum(f for f, _ in gathered)
    if dist.get_rank() == 0:
        print(f"world={dist.get_world_size()} tp={tp} ep={ep} edp={mpu.get_expert_data_parallel_world_size()}")
        for rank, (_, rank_lines) in enumerate(gathered):
            print()
            for line in rank_lines:
                print(f"rank {rank} {line}")
        print(f"\n{'PASS' if total == 0 else f'FAIL ({total} rank-checks failed)'}")
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    raise SystemExit(0 if total == 0 else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
