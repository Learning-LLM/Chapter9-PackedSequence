"""Check the sequence-partitioned router against one that sees the whole sequence.

With the all-to-all dispatcher and TP > 1, each TP rank routes only its own
``1/tp`` shard of the tokens (phase 4). The aux loss, the z-loss and the router
weight's gradient must still come out as if one router had seen the whole
sequence, which is what chapter 6's all-gather path does. This script runs both
on the same tokens and weights:

* **reference**: the all-gather router on all ``T`` tokens, identical on every
  rank;
* **under test**: the all-to-all router, each TP rank on its ``T / tp`` rows. Its
  weight gradient is summed over TP exactly as the gradient sync does it,
  through ``Transformer.parameters_for_sequence_parallel_allreduce``.

Compared on every rank: probabilities and routing map of its rows, the logged
aux loss, the input gradient of its rows and the router weight gradient. The
loss coefficients are large, and one case has no main-loss gradient at all, so
a mis-scaled aux or z-loss cannot hide behind the main gradient.

::

    torchrun --standalone --nproc-per-node 4 -m tools.check_router \\
        --tensor-model-parallel-size 2
"""

from __future__ import annotations

import argparse
import os
import traceback

# NGC containers force TF32 for fp32 matmuls; the comparison needs real fp32.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch
import torch.distributed as dist
import torch.nn as nn

from model import parallel_state as mpu
from model.config import TransformerConfig
from model.moe.moe_utils import MoEAuxLossAutoScaler, collect_aux_losses_for_logging
from model.moe.router import TopKRouter
from model.transformer import Transformer

NUM_TOKENS = 96
D_MODEL = 64
NUM_EXPERTS = 8
TOLERANCE = 1e-5


def _config(tp: int, dispatcher: str, score_function: str, pre_softmax: bool) -> TransformerConfig:
    return TransformerConfig(
        d_model=D_MODEL,
        num_heads=4,
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1,
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=2,
        moe_token_dispatcher_type=dispatcher,
        moe_router_score_function=score_function,
        moe_router_pre_softmax=pre_softmax,
        moe_aux_loss_coeff=1.0,
        moe_z_loss_coeff=0.1,
    )


def _route(router: TopKRouter, x: torch.Tensor, grad: torch.Tensor):
    """Forward and backward; returns probs, map, logged aux loss, x grad, weight grad."""
    x = x.clone().requires_grad_(True)
    router.zero_grad(set_to_none=True)
    probs, routing_map = router(x)
    probs.backward(grad)
    (logged,) = collect_aux_losses_for_logging()
    return probs.detach(), routing_map, logged, x.grad, router.weight.grad


def _rel_err(got: torch.Tensor | None, want: torch.Tensor) -> float:
    if got is None:
        return float("inf")
    if got.shape != want.shape:
        return float("inf")
    return float((got.float() - want.float()).abs().max() / want.float().abs().max().clamp_min(1e-12))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=2)
    args = p.parse_args()
    tp = args.tensor_model_parallel_size

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    dist.init_process_group(backend="nccl")
    mpu.initialize_model_parallel(tp, sequence_parallel=tp > 1)
    MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=device))
    tp_rank = mpu.get_tensor_model_parallel_rank()
    rows = slice(tp_rank * NUM_TOKENS // tp, (tp_rank + 1) * NUM_TOKENS // tp)

    lines: list[str] = []
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        lines.append(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))

    g = torch.Generator().manual_seed(3)
    x = torch.randn(NUM_TOKENS, D_MODEL, generator=g).to(device)
    main_grad = torch.randn(NUM_TOKENS, NUM_EXPERTS, generator=g).to(device)

    for score_function, pre_softmax in (("softmax", False), ("softmax", True), ("sigmoid", False)):
        for grad_name, grad in (("main+aux+z", main_grad), ("aux+z only", torch.zeros_like(main_grad))):
            label = f"{score_function:<7} pre_softmax={str(pre_softmax):<5} {grad_name:<10}"
            torch.manual_seed(0)
            ref = TopKRouter(_config(tp, "allgather", score_function, pre_softmax)).to(device)
            sut = TopKRouter(_config(tp, "alltoall", score_function, pre_softmax)).to(device)
            sut.load_state_dict(ref.state_dict())

            ref_probs, ref_map, ref_logged, ref_x_grad, ref_w_grad = _route(ref, x, grad)
            probs, routing_map, logged, x_grad, _ = _route(sut, x[rows], grad[rows])
            # Sum the partial weight gradients over TP the way the grad sync
            # does: through the params the model says need it.
            holder = nn.ModuleDict({"router": sut})
            for param in Transformer.parameters_for_sequence_parallel_allreduce(holder):
                if tp > 1:
                    dist.all_reduce(param.grad, group=mpu.get_tensor_model_parallel_group())
            w_grad = sut.weight.grad

            errors = {
                "probs": _rel_err(probs, ref_probs[rows]),
                "logged aux loss": _rel_err(logged, ref_logged),
                "input grad": _rel_err(x_grad, ref_x_grad[rows]),
                "router weight grad": _rel_err(w_grad, ref_w_grad),
            }
            worst = max(errors, key=errors.get)
            check(f"{label} routing map identical", torch.equal(routing_map, ref_map[rows]))
            check(
                f"{label} probs, aux loss and grads match",
                errors[worst] <= TOLERANCE,
                f"(max rel err {errors[worst]:.1e} in {worst})",
            )

    # Every rank checked its own shard; rank 0 prints the worst of each line.
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (failures, lines))
    total = sum(f for f, _ in gathered)
    if dist.get_rank() == 0:
        print(f"world={dist.get_world_size()} tp={tp} tokens={NUM_TOKENS} ({NUM_TOKENS // tp} per TP rank)\n")
        for i, line in enumerate(lines):
            print(next((r[i] for _, r in gathered if "FAIL" in r[i]), line))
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
