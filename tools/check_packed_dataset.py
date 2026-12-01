"""Check the packed dataset against the unpacked token stream it is built from.

The packed layout is rebuilt here from first principles, without the packing
code's arithmetic: every corpus row is ``tokens + [EOS]``, EOS appears nowhere
else, and the packed rows laid end to end are that stream with padding
inserted after each EOS. For every ``--pad-multiple`` it checks, over every
row:

* **tokens** — the packed rows' real (non-padding) tokens are exactly the
  unpacked stream, in order, and padding only ever follows an EOS or padding;
* **boundaries** — ``cu_seqlens`` starts at 0, ends at ``seq_len``, is then
  repeated up to its fixed width, and its interior boundaries are exactly
  the document starts: the first multiple of ``pad_multiple`` after each EOS;
* **divisibility** — every document part is a multiple of ``pad_multiple``
  long, which is what the per-document zigzag split of context parallelism
  needs;
* **positions** — ``position_ids`` count from 0 within every part;
* **targets** — a real token's target is the next real token of the stream,
  except after EOS; EOS and padding have ``IGNORE_INDEX``. A row's last
  token keeps its target when its document continues in the next row;
* **determinism** — building the dataset twice gives the same fingerprint.

Under ``torchrun`` it also checks that :func:`verify_dataset_consistency`
passes for identical datasets and raises on every rank when one rank's
fingerprint differs::

    python -m tools.check_packed_dataset --seq-len 256 --pad-multiple 1 2 4 8
    torchrun --standalone --nproc-per-node 2 -m tools.check_packed_dataset
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist

from train.dataset import IGNORE_INDEX, DatasetArgs, PackedTextDataset
from train.distributed import verify_dataset_consistency


def _check(packed: PackedTextDataset, stream: torch.Tensor, eos: int) -> list[str]:
    seq_len, multiple = packed.args.seq_len, packed.args.pad_multiple
    pad = packed.pad_token_id
    tokens = packed.data.reshape(-1)
    labels = packed.labels.reshape(-1)
    positions = packed.position_ids.reshape(-1)
    failures = []

    real = tokens != pad
    real_tokens = tokens[real]
    n = min(real_tokens.numel(), stream.numel())
    if not torch.equal(real_tokens[:n], stream[:n]):
        first = (real_tokens[:n] != stream[:n]).nonzero()[0].item()
        failures.append(f"real tokens differ from the stream at real token {first}")
    if n < 0.99 * stream.numel():
        failures.append("the packed rows cover less than 99% of the stream")
    previous = torch.cat((torch.tensor([eos]), tokens[:-1]))
    if not ((previous[~real] == eos) | (previous[~real] == pad)).all():
        failures.append("padding that does not follow an EOS or padding")

    # Document starts: the first multiple of pad_multiple after every EOS.
    eos_at = (tokens == eos).nonzero().squeeze(1)
    doc_starts = (eos_at + multiple) // multiple * multiple
    doc_starts = doc_starts[doc_starts < tokens.numel()]
    expected_boundaries = torch.zeros(tokens.numel(), dtype=torch.bool)
    expected_boundaries[doc_starts] = True
    expected_boundaries[::seq_len] = True

    got_boundaries = torch.zeros(tokens.numel(), dtype=torch.bool)
    cu = packed.cu_seqlens.long()
    rows = cu.size(0)
    if not (cu[:, 0] == 0).all():
        failures.append("cu_seqlens does not start at 0")
    if not (cu[:, -1] == seq_len).all():
        failures.append("cu_seqlens does not end at seq_len")
    if not (cu[:, 1:] >= cu[:, :-1]).all():
        failures.append("cu_seqlens decreases")
    lengths = cu[:, 1:] - cu[:, :-1]
    if not (lengths % multiple == 0).all():
        failures.append(f"a document part is not a multiple of {multiple} long")
    # A zero-length part may only appear after the row is complete.
    ghost = lengths == 0
    if not (ghost.int().cummax(dim=1).values.bool() == ghost).all():
        failures.append("a zero-length part before the end of a row")
    starts = (cu[:, :-1] + torch.arange(rows).unsqueeze(1) * seq_len)[~ghost]
    got_boundaries[starts] = True
    if not torch.equal(got_boundaries, expected_boundaries):
        first = (got_boundaries != expected_boundaries).nonzero()[0].item()
        failures.append(f"cu_seqlens boundaries differ from the document starts at stream {first}")
    if packed.parts_per_row.max().item() + 1 != cu.size(1):
        failures.append("cu_seqlens is wider than its fullest row needs")

    # Positions restart at every boundary and count up by one in between.
    index = torch.arange(tokens.numel())
    last_start = torch.where(expected_boundaries, index, torch.zeros_like(index)).cummax(0).values
    if not torch.equal(positions, index - last_start):
        failures.append("position_ids do not count from 0 within each part")

    # Targets: the next real token, unless this token ends a document.
    expected_labels = torch.full_like(labels, IGNORE_INDEX)
    real_at = real.nonzero().squeeze(1)
    follows = real_tokens[:-1] != eos
    expected_labels[real_at[:-1][follows]] = real_tokens[1:][follows]
    # The very last real token's successor was cut off with the final partial row.
    expected_labels[real_at[-1]] = labels[real_at[-1]]
    if not torch.equal(labels, expected_labels):
        first = (labels != expected_labels).nonzero()[0].item()
        failures.append(f"labels differ at stream position {first}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--pad-multiple", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("gloo")
    main_rank = not distributed or dist.get_rank() == 0

    def build(**kwargs) -> PackedTextDataset:
        return PackedTextDataset(DatasetArgs(seq_len=args.seq_len, cache_dir=args.cache_dir, **kwargs))

    unpacked = build()
    # The unpacked chunks overlap by nothing and drop only the tail, so their
    # concatenation is a prefix of the full stream.
    stream = unpacked.data.reshape(-1)
    eos = unpacked.tokenizer.eos_token_id

    failed = False
    for multiple in args.pad_multiple:
        packed = build(packed_sequences=True, pad_multiple=multiple)
        failures = _check(packed, stream, eos)
        if build(packed_sequences=True, pad_multiple=multiple).fingerprint() != packed.fingerprint():
            failures.append("building twice gave different fingerprints")
        if distributed:
            verify_dataset_consistency(packed.fingerprint(), torch.device("cpu"))
            try:
                skewed = packed.fingerprint() + (dist.get_rank() == 1)
                verify_dataset_consistency(skewed, torch.device("cpu"))
                failures.append("a differing fingerprint was not caught")
            except RuntimeError:
                pass
        stats = packed.packing_stats()
        if main_rank:
            verdict = "ok" if not failures else "FAIL: " + "; ".join(failures)
            print(
                f"[pad multiple {multiple}] {stats['rows']:,} rows, "
                f"{stats['parts_per_row_mean']:.2f} parts/row (max {stats['parts_per_row_max']}), "
                f"{100 * stats['padding_fraction']:.2f}% padding, "
                f"{100 * stats['ignored_target_fraction']:.2f}% targets ignored: {verdict}",
                flush=True,
            )
        failed |= bool(failures)

    if distributed:
        dist.destroy_process_group()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
