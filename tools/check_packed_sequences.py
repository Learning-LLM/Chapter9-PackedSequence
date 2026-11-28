"""Check a packed batch against every one of its documents run on its own.

Two models are built from the same seed, so their weights are bit-identical:

1. **Reference.** Every document of the batch goes through the model alone,
   as an ordinary unpacked sequence: causal attention over its own tokens,
   positions from 0. This is the chapter 8 code path, untouched by packing.
2. **Under test.** The packed rows go through in one forward, with their
   :class:`~model.packed_seq_params.PackedSeqParams`.

The batch is synthetic, a different one on every DP rank. Its rows cover the
edge cases: one document filling the row, many short documents, random
lengths, and zero-length "ghost" entries at the end of every ``cu_seqlens``.
Some targets are masked, including every document's last, so the DP ranks
hold different numbers of them. Every rank checks:

* **logits** — the packed logits equal the reference's at every position;
* **loss** — the packed and reference sums over this rank's targets agree;
* **gradients** — the packed model's, after the training code's own
  ``sync_gradients``, equal the reference's summed over DP. The packed loss is
  the trainer's :func:`~train.trainer.per_token_loss`, so this checks the
  global per-token mean through every grad-sync impl.

Run in fp32, where the two must match outright, and in bf16, where the packed
model's error against the fp32 reference must stay within twice the bf16
reference's own (chapter 8's criterion)::

    torchrun --standalone --nproc-per-node 2 -m tools.check_packed_sequences
    torchrun --standalone --nproc-per-node 4 -m tools.check_packed_sequences \\
        --tensor-model-parallel-size 2 --sequence-parallel --attention-backend sdpa

``--break`` feeds the packed model something deliberately wrong, to show the
check catches it: ``leak`` (every row one document, so attention crosses
documents), ``boundary`` (every boundary inside a row one token late) or
``mean`` (each rank's mean loss instead of the global per-token mean; only
visible at DP > 1). ``positions`` (positions run through the row instead of
restarting) is expected to *pass*: RoPE scores depend only on the offset
between two positions, and attention stays inside a document, so shifting a
whole document's positions changes nothing but rounding.
"""

from __future__ import annotations

import argparse
import os
import traceback

# NGC containers force TF32 for fp32 matmuls, whatever torch.backends says.
# The fp32 comparison needs real fp32.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch
import torch.distributed as dist

from model import parallel_state as mpu
from model.config import ATTENTION_BACKENDS, TransformerConfig
from model.packed_seq_params import PackedSeqParams
from model.random import model_parallel_manual_seed
from model.transformer import Transformer
from train.dataset import IGNORE_INDEX
from train.distributed import GRAD_SYNC_IMPLS, count_global_targets, sync_gradients, zero_gradients
from train.trainer import cross_entropy_sum, per_token_loss

VOCAB = 512
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 128
SEED = 1234
FP32_TOLERANCE = 2e-5
BF16_SLACK = 2.0
BF16_FLOOR = 1e-3
BREAKS = ("leak", "boundary", "mean", "positions")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--pad-multiple",
        type=int,
        default=None,
        help="Every document length is a multiple of this. Default: TP under SP "
        "(each document is also a reference sequence, which SP splits across TP), else 1.",
    )
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS, default="math")
    parser.add_argument(
        "--no-cudnn-sdpa",
        action="store_true",
        help="Disable cuDNN attention, so bf16 runs on flash attention (both models).",
    )
    parser.add_argument("--grad-sync-impl", choices=GRAD_SYNC_IMPLS, default="serial")
    parser.add_argument("--break", dest="break_", choices=BREAKS, default=None)
    parser.add_argument("--verbose", action="store_true", help="Print every tensor's bf16 errors (rank 0).")
    return parser.parse_args()


def _config(args) -> TransformerConfig:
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
        attention_backend=args.attention_backend,
    )


def _build(config: TransformerConfig, device) -> Transformer:
    model_parallel_manual_seed(SEED)
    return Transformer(config).to(device)


def _document_lengths(row: int, units: int, multiple: int, generator) -> list[int]:
    """Row 0: one document. Row 1: many of 1-3 units. Others: 2-6 random cuts."""
    if row == 0:
        return [units * multiple]
    if row == 1:
        lengths, left = [], units
        while left:
            n = min(left, int(torch.randint(1, 4, (1,), generator=generator)))
            lengths.append(n)
            left -= n
    else:
        parts = min(units, int(torch.randint(2, 7, (1,), generator=generator)))
        cuts = torch.randperm(units - 1, generator=generator)[: parts - 1] + 1
        bounds = [0, *sorted(cuts.tolist()), units]
        lengths = [b - a for a, b in zip(bounds, bounds[1:])]
    return [n * multiple for n in lengths]


def _batch(args, multiple: int, device):
    """``(input_ids, labels, position_ids, cu_seqlens, documents)`` for this DP rank.

    ``documents`` lists each row's ``(start, end)`` spans, which the reference
    runs one at a time. The TP ranks of a replica build the same batch.
    """
    seq_len = args.seq_len
    generator = torch.Generator().manual_seed(SEED + 1000 * mpu.get_data_parallel_rank())
    rows = [_document_lengths(r, seq_len // multiple, multiple, generator) for r in range(args.batch_size)]
    width = max(len(r) for r in rows) + 2  # at least one ghost document in every row

    input_ids = torch.randint(0, VOCAB, (args.batch_size, seq_len), generator=generator)
    labels = torch.randint(0, VOCAB, (args.batch_size, seq_len), generator=generator)
    labels[torch.rand(labels.shape, generator=generator) < 0.15] = IGNORE_INDEX
    position_ids = torch.empty_like(input_ids)
    cu_seqlens = torch.full((args.batch_size, width), seq_len, dtype=torch.int32)
    documents = []
    for b, lengths in enumerate(rows):
        start, spans = 0, []
        for i, n in enumerate(lengths):
            cu_seqlens[b, i] = start
            position_ids[b, start : start + n] = torch.arange(n)
            labels[b, start + n - 1] = IGNORE_INDEX  # the last token's successor is another document
            spans.append((start, start + n))
            start += n
        documents.append(spans)
    to = lambda t: t.to(device)
    return to(input_ids), to(labels), to(position_ids), to(cu_seqlens), documents


def _max_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    scale = expected.float().abs().max().clamp_min(1e-12)
    return ((actual.float() - expected.float()).abs().max() / scale).item()


def _norm_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    scale = expected.norm().clamp_min(1e-12)
    return ((actual.float() - expected).norm() / scale).item()


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.detach().clone() for name, p in model.named_parameters()}


def _run_packed(model, batch, dtype, args, num_targets):
    input_ids, labels, position_ids, cu_seqlens, _ = batch
    if args.break_ == "leak":
        cu_seqlens = torch.full_like(cu_seqlens, args.seq_len)
        cu_seqlens[:, 0] = 0
    if args.break_ == "boundary":
        interior = (cu_seqlens > 0) & (cu_seqlens < args.seq_len)
        cu_seqlens = cu_seqlens + interior.to(cu_seqlens.dtype)
    if args.break_ == "positions":
        position_ids = torch.arange(args.seq_len, device=input_ids.device).expand_as(position_ids)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    zero_gradients(model, optimizer, args.grad_sync_impl)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        logits = model(input_ids, packed_seq_params=PackedSeqParams(cu_seqlens, position_ids))
        loss_sum = cross_entropy_sum(logits.float(), labels)
    if args.break_ == "mean":
        loss = loss_sum / (labels != IGNORE_INDEX).sum()
    else:
        loss = per_token_loss(loss_sum, num_targets)
    loss.backward()
    sync_gradients(model, impl=args.grad_sync_impl)
    return logits.detach().float(), loss_sum.detach(), _grads(model)


def _run_reference(model, batch, dtype, num_targets):
    """Each document alone. Gradients summed over DP, not averaged: they are already the answer.

    Only the sequence-parallel sum over TP is applied, since that is part of
    computing a gradient rather than averaging replicas.
    """
    input_ids, labels, _, _, documents = batch
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    zero_gradients(model, optimizer, "serial")
    logits = torch.empty(*input_ids.shape, VOCAB, device=input_ids.device)
    loss_sum = torch.zeros((), device=input_ids.device)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        for b, spans in enumerate(documents):
            for start, end in spans:
                doc_logits = model(input_ids[b : b + 1, start:end])
                logits[b, start:end] = doc_logits[0].float()
                loss_sum = loss_sum + cross_entropy_sum(doc_logits.float(), labels[b : b + 1, start:end])
    (loss_sum / num_targets).backward()
    if mpu.sequence_parallel_is_enabled():
        for param in model.parameters_for_sequence_parallel_allreduce():
            dist.all_reduce(param.grad, group=mpu.get_tensor_model_parallel_group())
    for param in model.parameters():
        dist.all_reduce(param.grad, group=mpu.get_data_parallel_group(with_context_parallel=True))
    return logits.detach(), loss_sum.detach(), _grads(model)


def _check(args, device, failures) -> None:
    multiple = args.pad_multiple or (args.tensor_model_parallel_size if args.sequence_parallel else 1)
    if args.seq_len % multiple != 0:
        raise ValueError(f"--seq-len ({args.seq_len}) must be a multiple of the pad multiple ({multiple})")
    batch = _batch(args, multiple, device)
    num_targets, work = count_global_targets(batch[1], IGNORE_INDEX)
    work.wait()

    reference = _build(_config(args), device)
    model = _build(_config(args), device)
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        if not torch.equal(p, q):
            failures.append(f"init: '{name}' differs from the reference")
            return

    def run_both(dtype):
        return _run_reference(reference, batch, dtype, num_targets), _run_packed(model, batch, dtype, args, num_targets)

    def errors(actual, exact, err=_max_rel_err):
        logits, loss_sum, grads = actual
        exact_logits, exact_loss_sum, exact_grads = exact
        return {
            "logits": err(logits, exact_logits),
            "loss": abs(loss_sum.item() - exact_loss_sum.item()) / abs(exact_loss_sum.item()),
            **{name: err(grads[name], g) for name, g in exact_grads.items()},
        }

    exact, packed_fp32 = run_both(torch.float32)
    fp32_errors = errors(packed_fp32, exact)
    for name, err in fp32_errors.items():
        if err > FP32_TOLERANCE:
            failures.append(f"[float32] {name}: max rel err {err:.2e} > {FP32_TOLERANCE:.0e}")

    ref_bf16, packed_bf16 = run_both(torch.bfloat16)
    ref_errors = errors(ref_bf16, exact, _norm_rel_err)
    packed_errors = errors(packed_bf16, exact, _norm_rel_err)
    ratios = {name: packed_errors[name] / max(ref_errors[name], BF16_FLOOR) for name in packed_errors}
    for name, ratio in ratios.items():
        if ratio > BF16_SLACK:
            failures.append(
                f"[bfloat16] {name}: err vs fp32 {packed_errors[name]:.2e}, "
                f"{ratio:.1f}x the reference's own {ref_errors[name]:.2e}"
            )

    if args.verbose and dist.get_rank() == 0:
        print("  bf16 err vs fp32:  reference  packed   ratio", flush=True)
        for name in packed_errors:
            print(
                f"    {name:<36} {ref_errors[name]:.2e} {packed_errors[name]:.2e} {ratios[name]:6.2f}",
                flush=True,
            )
    if dist.get_rank() == 0:
        documents = sum(len(spans) for spans in batch[4])
        worst_fp32 = max(fp32_errors, key=fp32_errors.get)
        worst_bf16 = max(ratios, key=ratios.get)
        print(
            f"  rank 0: {documents} documents in {args.batch_size} rows, "
            f"{int(num_targets)} targets over DP\n"
            f"  [float32] worst err {fp32_errors[worst_fp32]:.2e} ('{worst_fp32}')\n"
            f"  [bfloat16] worst err vs fp32 {ratios[worst_bf16]:.2f}x the reference's "
            f"({packed_errors[worst_bf16]:.2e} vs {ref_errors[worst_bf16]:.2e}, '{worst_bf16}')",
            flush=True,
        )


def main() -> None:
    args = _parse_args()
    if args.no_cudnn_sdpa:
        torch.backends.cuda.enable_cudnn_sdp(False)
    dist.init_process_group("nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    failures: list[str] = []
    try:
        mpu.initialize_model_parallel(args.tensor_model_parallel_size, sequence_parallel=args.sequence_parallel)
        if dist.get_rank() == 0:
            print(
                f"check_packed_sequences: world={dist.get_world_size()} "
                f"tp={args.tensor_model_parallel_size} dp={mpu.get_data_parallel_world_size()} "
                f"sp={args.sequence_parallel} attn={args.attention_backend} S={args.seq_len} "
                f"grad_sync={args.grad_sync_impl}"
                + (" cudnn_sdpa=off" if args.no_cudnn_sdpa else "")
                + (f" BREAK={args.break_}" if args.break_ else ""),
                flush=True,
            )
        _check(args, device, failures)
    except Exception:
        failures.append(traceback.format_exc())

    failed = torch.tensor([len(failures)], device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    for failure in failures:
        print(f"[rank {dist.get_rank()}] FAIL {failure}", flush=True)
    if dist.get_rank() == 0:
        print("[ok] packed sequences match the per-document reference" if not failed.item() else "FAILED", flush=True)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    if failed.item():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
