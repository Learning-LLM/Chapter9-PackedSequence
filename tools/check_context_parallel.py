"""Check a context-parallel model against the same model run on whole sequences.

Both models are built in one process, in a CP > 1 world, from the same seed,
so their weights are bit-identical:

1. **Reference.** ``context_parallel_size = 1``: every CP rank runs the whole
   sequence through the model, exactly as a chapter 7 run would.
2. **Under test.** ``context_parallel_size = cp``: every CP rank runs only its
   zigzag ``S / cp`` tokens, and attention reaches the other ranks' keys and
   values with ``--cp-comm-type`` (``p2p`` ring attention by default, or
   ``all_gather``).

Every rank feeds both the same batch and checks:

* **split** — :func:`get_batch_on_this_cp_rank` keeps exactly the tokens at
  :func:`zigzag_positions`, and the CP ranks' pieces tile the sequence;
* **logits** — the CP model's logits equal the reference's at this rank's
  positions;
* **loss** — the mean of the CP ranks' losses equals the reference loss (each
  rank holds the same number of tokens, so the mean of means is the mean);
* **gradients** — after :func:`train.distributed.sync_gradients` (which
  averages over DP x CP), every parameter's gradient equals the reference's,
  which is not averaged at all (each rank already ran the whole batch).

The sync is the training code's own, so this also checks that the gradient
group and divisor include CP. Run in fp32, where CP must match outright, and
in bf16, where its error against the fp32 reference must stay within twice
the bf16 reference model's own::

    torchrun --standalone --nproc-per-node 2 -m tools.check_context_parallel \\
        --context-parallel-size 2
    torchrun --standalone --nproc-per-node 4 -m tools.check_context_parallel \\
        --context-parallel-size 2 --tensor-model-parallel-size 2 --sequence-parallel

**MoE.** With ``--num-moe-experts`` every layer is an MoE layer, with a
strong aux loss and z-loss so that their gradients are not lost in the main
loss's. The router weight's gradient then checks the statistics all-reduce
over CP (or TP x CP) and the aux-loss scale of ``cp``, and every rank also
compares the *logged* aux loss, which must be the whole sequence's. With
``--expert-model-parallel-size`` the experts are sharded across the DP x CP
ranks, and the all-to-all crosses CP ranks::

    torchrun --standalone --nproc-per-node 4 -m tools.check_context_parallel \\
        --context-parallel-size 4 --num-moe-experts 8 \\
        --moe-token-dispatcher-type alltoall --expert-model-parallel-size 4

Routing is dropless: with a capacity factor, capacity is per rank (as in
Megatron), so splitting a sequence legitimately changes which tokens drop.
In bf16 each model replays its fp32 run's expert choices (see
:class:`_PinnedTopK`); ``--no-pin-routing`` shows why.
"""

from __future__ import annotations

import argparse
import os
import traceback

# NGC containers force TF32 for fp32 matmuls, whatever torch.backends says.
# The fp32 comparison needs real fp32: the two paths sum attention in a
# different order, which TF32 amplifies to ~1e-3.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch
import torch.distributed as dist
import torch.nn.functional as F

from model import parallel_state as mpu
from model.config import ATTENTION_BACKENDS, CP_COMM_TYPES, TransformerConfig
from model.config import MOE_TOKEN_DISPATCHER_TYPES
from model.context_parallel import get_batch_on_this_cp_rank, zigzag_positions
from model.moe import MoEAuxLossAutoScaler, TopKRouter, collect_aux_losses_for_logging, moe_utils
from model.random import model_parallel_manual_seed
from model.transformer import Transformer
from train.distributed import GRAD_SYNC_IMPLS, is_expert_param, sync_gradients, zero_gradients

VOCAB = 512
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 128
BATCH = 2
SEED = 1234
# Errors are relative to the exact tensor's largest magnitude.
FP32_TOLERANCE = 2e-5
# bf16: the CP model's error against fp32 may be this many times the
# reference model's own (with the reference's error floored, so a lucky
# near-exact reference does not make the ratio meaningless).
BF16_SLACK = 2.0
BF16_FLOOR = 1e-3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--context-parallel-size", type=int, default=2)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--cp-comm-type", choices=CP_COMM_TYPES, default="p2p")
    parser.add_argument(
        "--attention-backend",
        choices=ATTENTION_BACKENDS,
        default="math",
        help="For both models: with 'sdpa' the reference uses the fused kernels too.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print every tensor's bf16 errors (rank 0)."
    )
    parser.add_argument(
        "--grad-sync-impl",
        choices=GRAD_SYNC_IMPLS,
        default="serial",
        help="Which gradient sync to run on both models.",
    )
    moe = parser.add_argument_group("MoE (every layer)")
    moe.add_argument("--num-moe-experts", type=int, default=None)
    moe.add_argument("--expert-model-parallel-size", type=int, default=1)
    moe.add_argument(
        "--moe-token-dispatcher-type", choices=MOE_TOKEN_DISPATCHER_TYPES, default="allgather"
    )
    moe.add_argument("--moe-router-topk", type=int, default=2)
    moe.add_argument("--moe-aux-loss-coeff", type=float, default=0.1)
    moe.add_argument("--moe-z-loss-coeff", type=float, default=0.01)
    moe.add_argument(
        "--aux-scale",
        type=float,
        default=None,
        help="Override the CP model's aux-loss backward scale (default: CP, as the "
        "trainer sets it). For demonstrating what a wrong scale does.",
    )
    moe.add_argument(
        "--no-pin-routing",
        action="store_true",
        help="Let bf16 pick its own experts instead of replaying fp32's (see _PinnedTopK).",
    )
    return parser.parse_args()


def _moe_kwargs(args) -> dict:
    if args.num_moe_experts is None:
        return {}
    return dict(
        num_moe_experts=args.num_moe_experts,
        expert_model_parallel_size=args.expert_model_parallel_size,
        moe_token_dispatcher_type=args.moe_token_dispatcher_type,
        moe_router_topk=args.moe_router_topk,
        moe_aux_loss_coeff=args.moe_aux_loss_coeff,
        moe_z_loss_coeff=args.moe_z_loss_coeff,
    )


def _config(args, cp: int) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=VOCAB,
        max_seq_len=args.seq_len,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        dropout=0.0,
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        sequence_parallel=args.sequence_parallel,
        context_parallel_size=cp,
        cp_comm_type=args.cp_comm_type,
        attention_backend=args.attention_backend,
        **_moe_kwargs(args),
    )


def _build(config: TransformerConfig, device) -> Transformer:
    model_parallel_manual_seed(SEED)
    return Transformer(config).to(device)


def _max_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    scale = expected.float().abs().max().clamp_min(1e-12)
    return ((actual.float() - expected.float()).abs().max() / scale).item()


def _norm_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """``‖actual − expected‖ / ‖expected‖``: rounding noise averaged over the tensor.

    The bf16 comparison uses this rather than the max element, which on a
    32-element bias shard is one draw of noise and swings by 2x between two
    equally accurate computations.
    """
    expected = expected.float()
    scale = expected.norm().clamp_min(1e-12)
    return ((actual.float() - expected).norm() / scale).item()


class _PinnedTopK:
    """``moe_utils``'s ``torch``, with ``topk`` recording or replaying its choices.

    Top-k routing is discontinuous: a token whose two best logits nearly tie
    can pick a different expert under bf16 rounding, which moves that
    expert's gradient by a whole token's contribution. The reference and the
    CP model round in different places, so they flip *different* tokens, and
    no tolerance separates that from a bug. So each model's bf16 run replays
    the expert choices of its own fp32 run (which match the reference's),
    while the values are still gathered from the live bf16 logits.
    """

    def __init__(self, replay=None):
        self.choices = [] if replay is None else list(replay)
        self.replay = replay is not None

    def topk(self, input, k, dim=-1):
        if not self.replay:
            values, indices = torch.topk(input, k=k, dim=dim)
            self.choices.append(indices)
            return values, indices
        indices = self.choices.pop(0)
        return input.gather(dim, indices), indices

    def __getattr__(self, name):
        return getattr(torch, name)


def _run(model, input_ids, labels, dtype, aux_scale, impl=None, pinned=None):
    """Forward, loss, backward; then ``impl``'s gradient sync, if one is given.

    The reference passes none: every rank ran the same whole batch, so its
    gradients are already the answer and need no averaging. Sending them
    through the sync under test would hide a wrong divisor, which would scale
    both sides alike. Only the sequence-parallel sum over TP is done for it,
    since that is part of computing the gradient rather than averaging it.

    With EP > 1 one correction remains: the reference's EP peers hold copies of
    the same batch, so the all-to-all brings each expert every token ``ep``
    times over, and its gradient is ``ep`` times the answer.

    ``pinned`` is a :class:`_PinnedTopK` to route through (see there).

    Returns ``(logits, loss, grads, logged aux losses, routing maps)``.
    """
    collect_aux_losses_for_logging()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(aux_scale, device=input_ids.device))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    zero_gradients(model, optimizer, impl or "serial")
    routing = []
    hooks = [
        m.register_forward_hook(lambda _m, _i, out: routing.append(out[1].detach().clone()))
        for m in model.modules()
        if isinstance(m, TopKRouter)
    ]
    if pinned is not None:
        moe_utils.torch = pinned
    try:
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(input_ids)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1))
    finally:
        moe_utils.torch = torch
        for hook in hooks:
            hook.remove()
    if pinned is not None and pinned.replay and pinned.choices:
        raise RuntimeError(f"{len(pinned.choices)} pinned top-k choices were not replayed")
    loss.backward()
    if impl is not None:
        sync_gradients(model, impl=impl)
    else:
        if mpu.sequence_parallel_is_enabled():
            for param in model.parameters_for_sequence_parallel_allreduce():
                dist.all_reduce(param.grad, group=mpu.get_tensor_model_parallel_group())
        ep = mpu.get_expert_model_parallel_world_size()
        if ep > 1:
            for param in model.parameters():
                if is_expert_param(param):
                    param.grad /= ep
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    aux = collect_aux_losses_for_logging()
    aux = torch.stack(aux).float() if aux else None
    return logits.detach().float(), loss.detach(), grads, aux, routing


def _check_split(args, device, failures):
    cp = mpu.get_context_parallel_world_size()
    cp_rank = mpu.get_context_parallel_rank()
    full = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(BATCH, -1)
    mine = get_batch_on_this_cp_rank(full)
    positions = zigzag_positions(args.seq_len, cp, cp_rank, device)
    if not torch.equal(mine[0], positions):
        failures.append(f"split: kept {mine[0].tolist()}, expected {positions.tolist()}")

    pieces = [torch.empty_like(positions) for _ in range(cp)]
    dist.all_gather(pieces, positions, group=mpu.get_context_parallel_group())
    if not torch.equal(torch.sort(torch.cat(pieces)).values, torch.arange(args.seq_len, device=device)):
        failures.append("split: the CP ranks' positions do not tile the sequence")


def _check(args, device, failures) -> None:
    """fp32: CP must match the reference outright. bf16: no worse than the reference.

    Two bf16 runs that round in different places cannot be held to a fixed
    tolerance against each other: some gradients are pure rounding noise
    (``k_proj.bias``'s is exactly zero in exact arithmetic — a shift shared
    by every key cancels in the softmax). So in bf16 both models are
    measured against the *fp32* reference, and the CP model's error must
    stay within ``BF16_SLACK`` times the reference model's own, both
    measured as relative norm errors.
    """
    cp = mpu.get_context_parallel_world_size()
    cp_rank = mpu.get_context_parallel_rank()
    positions = zigzag_positions(args.seq_len, cp, cp_rank, device)

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    input_ids = torch.randint(0, VOCAB, (BATCH, args.seq_len), generator=generator).to(device)
    labels = torch.randint(0, VOCAB, (BATCH, args.seq_len), generator=generator).to(device)

    reference = _build(_config(args, 1), device)
    model = _build(_config(args, cp), device)
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        if not torch.equal(p, q):
            failures.append(f"init: '{name}' differs from the reference")
            return

    # The trainer's aux-loss backward scale under CP (see MoEAuxLossAutoScaler).
    aux_scale = float(cp) if args.aux_scale is None else args.aux_scale

    def run_both(dtype, pins=(None, None)):
        ref = _run(reference, input_ids, labels, dtype, aux_scale=1.0, pinned=pins[0])
        logits, loss, grads, aux, routing = _run(
            model,
            get_batch_on_this_cp_rank(input_ids),
            get_batch_on_this_cp_rank(labels),
            dtype,
            aux_scale,
            args.grad_sync_impl,
            pinned=pins[1],
        )
        mean_loss = loss.clone()
        dist.all_reduce(mean_loss, group=mpu.get_context_parallel_group())
        mean_loss /= cp
        # The reference's logits at this rank's positions, to line up with the CP model's.
        return (ref[0][:, positions], *ref[1:]), (logits, mean_loss, grads, aux, routing)

    def errors(actual, exact, err=_max_rel_err):
        logits, loss, grads, aux, _ = actual
        exact_logits, exact_loss, exact_grads, exact_aux, _ = exact
        found = {
            "logits": err(logits, exact_logits),
            "loss": abs(loss.item() - exact_loss.item()) / abs(exact_loss.item()),
            **{name: err(grads[name], g) for name, g in exact_grads.items()},
        }
        if exact_aux is not None:
            # Logged per MoE layer: the whole sequence's aux loss, on every rank.
            found["aux loss (logged)"] = _max_rel_err(aux, exact_aux)
        return found

    pin = args.num_moe_experts is not None and not args.no_pin_routing
    records = (_PinnedTopK(), _PinnedTopK()) if pin else (None, None)
    exact, cp_fp32 = run_both(torch.float32, records)
    fp32_errors = errors(cp_fp32, exact)
    for name, err in fp32_errors.items():
        if not err <= FP32_TOLERANCE:  # NaN fails too
            failures.append(f"[float32] {name}: max rel err {err:.2e} > {FP32_TOLERANCE:.0e}")

    replays = tuple(_PinnedTopK(r.choices) for r in records) if pin else (None, None)
    ref_bf16, cp_bf16 = run_both(torch.bfloat16, replays)
    if exact[4]:
        # Tokens whose expert choice changed in bf16 (zero when pinned).
        def flips(bf16, fp32):
            return sum(int((a != b).any(dim=-1).sum()) for a, b in zip(bf16, fp32))

        counts = torch.tensor([flips(ref_bf16[4], exact[4]), flips(cp_bf16[4], cp_fp32[4])], device=device)
        dist.all_reduce(counts[1:], group=mpu.get_context_parallel_group())
        if dist.get_rank() == 0:
            print(
                f"  [bfloat16] routing {'pinned to fp32' if pin else 'free'}; tokens that "
                f"changed expert: reference {counts[0].item()}, CP {counts[1].item()}",
                flush=True,
            )
    ref_errors = errors(ref_bf16, exact, _norm_rel_err)
    cp_errors = errors(cp_bf16, exact, _norm_rel_err)
    ratios = {
        name: cp_errors[name] / max(ref_errors[name], BF16_FLOOR) for name in cp_errors
    }
    for name, ratio in ratios.items():
        if not ratio <= BF16_SLACK:
            failures.append(
                f"[bfloat16] {name}: err vs fp32 {cp_errors[name]:.2e}, "
                f"{ratio:.1f}x the reference's own {ref_errors[name]:.2e}"
            )

    if args.verbose and dist.get_rank() == 0:
        print("  bf16 err vs fp32:  reference      CP   ratio", flush=True)
        for name in cp_errors:
            print(
                f"    {name:<36} {ref_errors[name]:.2e} {cp_errors[name]:.2e} {ratios[name]:6.2f}",
                flush=True,
            )
    if dist.get_rank() == 0:
        worst_fp32 = max(fp32_errors, key=fp32_errors.get)
        worst_bf16 = max(ratios, key=ratios.get)
        print(
            f"  [float32] loss {exact[1].item():.6f}; worst err "
            f"{fp32_errors[worst_fp32]:.2e} ('{worst_fp32}')\n"
            f"  [bfloat16] worst err vs fp32 {ratios[worst_bf16]:.2f}x the reference's "
            f"({cp_errors[worst_bf16]:.2e} vs {ref_errors[worst_bf16]:.2e}, '{worst_bf16}')",
            flush=True,
        )


def main() -> None:
    args = _parse_args()
    dist.init_process_group("nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    failures: list[str] = []
    try:
        mpu.initialize_model_parallel(
            args.tensor_model_parallel_size,
            expert_model_parallel_size=args.expert_model_parallel_size,
            context_parallel_size=args.context_parallel_size,
            sequence_parallel=args.sequence_parallel,
        )
        if dist.get_rank() == 0:
            moe = (
                f" moe={args.num_moe_experts}x top{args.moe_router_topk} "
                f"{args.moe_token_dispatcher_type} ep={args.expert_model_parallel_size}"
                if args.num_moe_experts
                else ""
            )
            print(
                f"check_context_parallel: world={dist.get_world_size()} "
                f"cp={args.context_parallel_size} tp={args.tensor_model_parallel_size} "
                f"dp={mpu.get_data_parallel_world_size()} sp={args.sequence_parallel} "
                f"comm={args.cp_comm_type} attn={args.attention_backend} "
                f"S={args.seq_len} grad_sync={args.grad_sync_impl}{moe}",
                flush=True,
            )
        _check_split(args, device, failures)
        _check(args, device, failures)
    except Exception:
        failures.append(traceback.format_exc())

    failed = torch.tensor([len(failures)], device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    for failure in failures:
        print(f"[rank {dist.get_rank()}] FAIL {failure}", flush=True)
    if dist.get_rank() == 0:
        print("[ok] context parallel matches the reference" if not failed.item() else "FAILED", flush=True)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    if failed.item():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
