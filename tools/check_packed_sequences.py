"""Check a packed batch against every one of its documents run on its own.

Two models are built from the same seed, so their weights are bit-identical:

1. **Reference.** Every document of the batch goes through the model alone,
   as an ordinary unpacked sequence: causal attention over its own tokens,
   positions from 0, no context parallelism. This is the chapter 8 code path,
   untouched by packing.
2. **Under test.** The packed rows go through in one forward, with their
   :class:`~model.packed_seq_params.PackedSeqParams`. Under
   ``--context-parallel-size`` every rank runs only its share of every
   document (the per-document zigzag split), and attention reaches the other
   ranks' keys and values by ``all_gather`` or the ``p2p`` ring.

The batch is synthetic, a different one on every DP rank (the CP ranks of a
replica share it). Its rows cover the edge cases: one document filling the
row, many short documents, random lengths, and zero-length "ghost" entries at
the end of every ``cu_seqlens``. Some targets are masked, including every
document's last, so the ranks hold different numbers of them. Every rank
checks:

* **logits** — the packed logits equal the reference's at every position this
  rank holds;
* **loss** — the packed sums over the replica's targets (summed over CP) and
  the reference's agree;
* **gradients** — the packed model's, after the training code's own
  ``sync_gradients`` (over DP x CP), equal the reference's summed over DP. The
  packed loss is the trainer's :func:`~train.trainer.per_token_loss`, so this
  checks the global per-token mean through every grad-sync impl.

Run in fp32, where the two must match outright, and in bf16, where the packed
model's error against the fp32 reference must stay within twice the bf16
reference's own (chapter 8's criterion)::

    torchrun --standalone --nproc-per-node 2 -m tools.check_packed_sequences
    torchrun --standalone --nproc-per-node 4 -m tools.check_packed_sequences \\
        --tensor-model-parallel-size 2 --sequence-parallel --attention-backend sdpa
    torchrun --standalone --nproc-per-node 4 -m tools.check_packed_sequences \\
        --context-parallel-size 2 --cp-comm-type p2p

``--break`` feeds the packed model something deliberately wrong, to show the
check catches it:

* ``leak`` — every row one document, so attention crosses documents;
* ``boundary`` — every boundary inside a row one pad multiple late;
* ``mean`` — each rank's mean loss instead of the global per-token mean (only
  visible when the ranks' target counts differ);
* ``keys`` (CP) — the mask assumes ``all_gather`` returns the keys in
  sequence order, rather than each rank's zigzag pieces in rank order;
* ``count`` (CP) — the targets counted before the split, so every CP rank
  counts the whole row's and the count is ``cp`` times too large;
* ``halves`` (CP ``p2p``) — the ring's half-blocks are the halves of the row,
  as in chapter 8, rather than the early and late half of every document;
* ``positions`` — each token's position is its index in the full row instead
  of restarting at every document (under CP, the zigzag split of
  ``arange(seq_len)``, not each rank's ``arange(seq_len / cp)``). This
  one is expected to *pass*: RoPE scores depend only on the offset between two
  positions, and attention stays inside a document, so shifting a whole
  document's positions changes nothing but rounding.
"""

from __future__ import annotations

import argparse
import math
import os
import traceback

# NGC containers force TF32 for fp32 matmuls, whatever torch.backends says.
# The fp32 comparison needs real fp32.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch
import torch.distributed as dist

from model import parallel_state as mpu
from model.config import ATTENTION_BACKENDS, CP_COMM_TYPES, TransformerConfig
from model.context_parallel import get_packed_batch_on_this_cp_rank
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
BREAKS = ("leak", "boundary", "mean", "keys", "count", "halves", "positions")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--context-parallel-size", type=int, default=1)
    parser.add_argument("--cp-comm-type", choices=CP_COMM_TYPES, default="all_gather")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--pad-multiple",
        type=int,
        default=None,
        help="Every document length is a multiple of this. Default: 2 x CP (the "
        "per-document split's rule), times TP under SP (each document is also a "
        "reference sequence, which SP splits across TP).",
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
    )


def _build(config: TransformerConfig, device) -> Transformer:
    model_parallel_manual_seed(SEED)
    return Transformer(config).to(device)


def _pad_multiple(args) -> int:
    if args.pad_multiple is not None:
        return args.pad_multiple
    cp = args.context_parallel_size
    multiple = 2 * cp if cp > 1 else 1
    if args.sequence_parallel:
        multiple = math.lcm(multiple, args.tensor_model_parallel_size)
    return multiple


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
    """``(input_ids, labels, position_ids, cu_seqlens, documents)``: this replica's whole rows.

    ``documents`` lists each row's ``(start, end)`` spans, which the reference
    runs one at a time. The TP and CP ranks of a replica build the same batch.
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


def _keys_in_sequence_order(params):
    """``--break keys``: the mask believes the gathered keys come in sequence order."""
    batch, local = params.position_ids.shape
    seq_len = local * params.context_parallel_size
    return torch.arange(seq_len, device=params.cu_seqlens.device).expand(batch, -1)


def _row_halves(params):
    """``--break halves``: chapter 8's half-blocks, the halves of the row rather than of each document."""
    batch, local = params.position_ids.shape
    token = torch.arange(local, device=params.cu_seqlens.device).expand(batch, -1)
    early, late = token[:, : local // 2], token[:, local // 2 :]
    return early, late, params.local_document_ids.gather(1, early)


_BREAK_PATCHES = {
    "keys": ("key_indices", _keys_in_sequence_order),
    "halves": ("half_indices", property(_row_halves)),
}


class _PatchPackedSeqParams:
    """Swap one member of :class:`PackedSeqParams` for a ``--break``, and put it back."""

    def __init__(self, name, value):
        self.name, self.value = name, value

    def __enter__(self):
        self.original = PackedSeqParams.__dict__[self.name]
        setattr(PackedSeqParams, self.name, self.value)

    def __exit__(self, *exc):
        setattr(PackedSeqParams, self.name, self.original)


def _run_packed(model, local, cu_seqlens, dtype, args, num_targets):
    """This rank's share of the packed rows; returns logits, the replica's loss sum, synced grads."""
    input_ids, labels, position_ids = local
    if args.break_ == "leak":
        cu_seqlens = torch.full_like(cu_seqlens, args.seq_len)
        cu_seqlens[:, 0] = 0
    if args.break_ == "boundary":
        interior = (cu_seqlens > 0) & (cu_seqlens < args.seq_len)
        cu_seqlens = cu_seqlens + interior.to(cu_seqlens.dtype) * _pad_multiple(args)
    if args.break_ == "positions":
        row = torch.arange(args.seq_len, device=input_ids.device).expand(cu_seqlens.size(0), -1)
        (position_ids,) = get_packed_batch_on_this_cp_rank(cu_seqlens, row)
    params = PackedSeqParams(
        cu_seqlens, position_ids, mpu.get_context_parallel_world_size(), mpu.get_context_parallel_rank()
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    zero_gradients(model, optimizer, args.grad_sync_impl)
    patch = _PatchPackedSeqParams(*_BREAK_PATCHES[args.break_]) if args.break_ in _BREAK_PATCHES else None
    if patch:
        patch.__enter__()
    try:
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(input_ids, packed_seq_params=params)
            loss_sum = cross_entropy_sum(logits.float(), labels)
        if args.break_ == "mean":
            loss = loss_sum / (labels != IGNORE_INDEX).sum()
        else:
            loss = per_token_loss(loss_sum, num_targets)
        # The ring reads the half indices again in its backward.
        loss.backward()
    finally:
        if patch:
            patch.__exit__()
    sync_gradients(model, impl=args.grad_sync_impl)
    replica_loss_sum = loss_sum.detach().clone()
    dist.all_reduce(replica_loss_sum, group=mpu.get_context_parallel_group())
    return logits.detach().float(), replica_loss_sum, _grads(model)


def _run_reference(model, batch, dtype, num_targets):
    """Each document alone. Gradients summed over DP, not averaged: they are already the answer.

    The CP ranks of a replica all run the same whole documents, so the sum is
    over DP only. Only the sequence-parallel sum over TP is applied besides,
    since that is part of computing a gradient rather than averaging replicas.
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
        dist.all_reduce(param.grad, group=mpu.get_data_parallel_group())
    return logits.detach(), loss_sum.detach(), _grads(model)


def _check_split(cu_seqlens, seq_len, device, failures) -> None:
    """The CP ranks' pieces tile every row, and every piece holds 1/cp of each document."""
    cp = mpu.get_context_parallel_world_size()
    positions = torch.arange(seq_len, device=device).expand(cu_seqlens.size(0), -1)
    (mine,) = get_packed_batch_on_this_cp_rank(cu_seqlens, positions)
    pieces = [torch.empty_like(mine) for _ in range(cp)]
    dist.all_gather(pieces, mine.contiguous(), group=mpu.get_context_parallel_group())
    if not torch.equal(torch.sort(torch.cat(pieces, dim=1), dim=1).values, positions):
        failures.append("split: the CP ranks' pieces do not tile the rows")
    boundaries = cu_seqlens[:, 1:].long().contiguous()
    doc_of = lambda t: torch.searchsorted(boundaries, t.contiguous(), right=True)
    width = cu_seqlens.size(1)
    full = torch.zeros(cu_seqlens.size(0), width, dtype=torch.long, device=device).scatter_add_(
        1, doc_of(positions), torch.ones_like(positions)
    )
    held = torch.zeros_like(full).scatter_add_(1, doc_of(mine), torch.ones_like(mine))
    if not torch.equal(held * cp, full):
        failures.append("split: a rank does not hold 1/cp of every document")


def _check(args, device, failures) -> None:
    cp = args.context_parallel_size
    multiple = _pad_multiple(args)
    if args.seq_len % multiple != 0:
        raise ValueError(f"--seq-len ({args.seq_len}) must be a multiple of the pad multiple ({multiple})")
    batch = _batch(args, multiple, device)
    input_ids, labels, position_ids, cu_seqlens, documents = batch
    if cp > 1:
        _check_split(cu_seqlens, args.seq_len, device, failures)
    local = get_packed_batch_on_this_cp_rank(cu_seqlens, input_ids, labels, position_ids)
    held = PackedSeqParams(cu_seqlens, local[2], cp, mpu.get_context_parallel_rank()).global_indices()

    # The trainer's count: each CP rank counts its own targets, summed over DP x CP.
    num_targets, work = count_global_targets(local[1], IGNORE_INDEX)
    work.wait()
    if args.break_ == "count":
        packed_targets, work = count_global_targets(labels, IGNORE_INDEX)
        work.wait()
    else:
        packed_targets = num_targets

    reference = _build(_config(args, 1), device)
    model = _build(_config(args, cp), device)
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        if not torch.equal(p, q):
            failures.append(f"init: '{name}' differs from the reference")
            return

    def run_both(dtype):
        ref_logits, *ref_rest = _run_reference(reference, batch, dtype, num_targets)
        # The reference's logits at this rank's tokens, to line up with the packed model's.
        ref = (ref_logits.gather(1, held.unsqueeze(-1).expand(-1, -1, VOCAB)), *ref_rest)
        return ref, _run_packed(model, local, cu_seqlens, dtype, args, packed_targets)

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
        if not err <= FP32_TOLERANCE:  # NaN fails too
            failures.append(f"[float32] {name}: max rel err {err:.2e} > {FP32_TOLERANCE:.0e}")

    ref_bf16, packed_bf16 = run_both(torch.bfloat16)
    ref_errors = errors(ref_bf16, exact, _norm_rel_err)
    packed_errors = errors(packed_bf16, exact, _norm_rel_err)
    ratios = {name: packed_errors[name] / max(ref_errors[name], BF16_FLOOR) for name in packed_errors}
    for name, ratio in ratios.items():
        if not ratio <= BF16_SLACK:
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
        n_documents = sum(len(spans) for spans in documents)
        worst_fp32 = max(fp32_errors, key=fp32_errors.get)
        worst_bf16 = max(ratios, key=ratios.get)
        print(
            f"  rank 0: {n_documents} documents in {args.batch_size} rows (pad multiple {multiple}), "
            f"{int(num_targets)} targets over DP x CP\n"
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
        mpu.initialize_model_parallel(
            args.tensor_model_parallel_size,
            context_parallel_size=args.context_parallel_size,
            sequence_parallel=args.sequence_parallel,
        )
        if dist.get_rank() == 0:
            print(
                f"check_packed_sequences: world={dist.get_world_size()} "
                f"tp={args.tensor_model_parallel_size} cp={args.context_parallel_size} "
                f"dp={mpu.get_data_parallel_world_size()} sp={args.sequence_parallel} "
                + (f"comm={args.cp_comm_type} " if args.context_parallel_size > 1 else "")
                + f"attn={args.attention_backend} S={args.seq_len} grad_sync={args.grad_sync_impl}"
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
