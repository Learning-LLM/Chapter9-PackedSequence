"""Hugging Face wikitext-2 dataset packed into fixed-length token chunks.

Two layouts of the same token stream (every non-empty row of the corpus, each
followed by an EOS):

* **Unpacked** (the default). The stream is cut into ``seq_len + 1`` chunks
  and every token attends to everything before it in its chunk, across
  document boundaries. Items are ``(input_ids, labels)``.
* **Packed** (``packed_sequences``). Each row plus its EOS is one
  *document*, and documents sharing a chunk stay independent: attention,
  positions and targets all stop at a document boundary. This is Megatron's
  ``GPTDataset`` with ``inter_document_masking`` (``--reset-position-ids
  --reset-attention-mask --eod-mask-loss``). Items are ``(input_ids, labels,
  position_ids, cu_seqlens)``; see :class:`PackedTextDataset`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# The target of a position that has none: the last token of a document (its
# successor belongs to the next document) and every padding position.
# F.cross_entropy ignores it by default.
IGNORE_INDEX = -100


@dataclass
class DatasetArgs:
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    split: str = "train"
    tokenizer_name: str = "gpt2"
    seq_len: int = 256
    cache_dir: str | None = None
    packed_sequences: bool = False
    # Every document is padded to a multiple of this. Context parallelism cuts
    # each document into 2 * cp chunks (Megatron's per-document zigzag), so it
    # must be a multiple of 2 * cp there; 1 means no padding.
    pad_multiple: int = 1


class PackedTextDataset(Dataset):
    """Tokenize a text corpus and cut the stream into ``seq_len`` chunks.

    **Packed layout.** Each document is ``tokens + [EOS]``, padded with a
    dedicated padding id up to a multiple of ``pad_multiple``. The padded
    documents are laid end to end and the stream is cut into rows of
    ``seq_len``, so a document longer than what is left of a row continues in
    the next one (Megatron's pretraining packing: nothing is wasted but the
    padding). Per row:

    * ``labels`` — the next token *of the same document*; ``IGNORE_INDEX`` at a
      document's last token and on padding. The last token of a row whose
      document continues keeps its target, the first token of the next row.
    * ``position_ids`` — restart at 0 at every document boundary and at the
      row start, as Megatron resets them per document part within a sample.
    * ``cu_seqlens`` — the boundaries of the row's document parts, ``[0, …,
      seq_len]``, then repeats of ``seq_len`` up to a fixed ``max_docs + 1``
      entries (zero-length "ghost" documents), so every row has the same shape
      and a CUDA graph can be replayed with any row's.

    Document starts are multiples of ``pad_multiple`` and so are row
    boundaries, so every document part is a multiple of ``pad_multiple`` long.
    The padding id is new (``len(tokenizer)``), so ``vocab_size`` grows by one:
    padding is never a target, and EOS, a real token here, keeps a trainable
    embedding.
    """

    def __init__(self, args: DatasetArgs) -> None:
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name, cache_dir=args.cache_dir
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        raw = load_dataset(
            args.dataset_name,
            args.dataset_config,
            split=args.split,
            cache_dir=args.cache_dir,
        )

        eos_id = self.tokenizer.eos_token_id
        ids: list[int] = []
        doc_lengths: list[int] = []
        for row in raw:
            text = row["text"]
            if not text.strip():
                continue
            tokens = self.tokenizer.encode(text)
            ids.extend(tokens)
            ids.append(eos_id)
            doc_lengths.append(len(tokens) + 1)

        if args.packed_sequences:
            self._pack(np.asarray(ids, dtype=np.int64), np.asarray(doc_lengths, dtype=np.int64))
            return

        chunk = args.seq_len + 1
        n_chunks = len(ids) // chunk
        if n_chunks == 0:
            raise RuntimeError(
                f"Corpus is too small for seq_len={args.seq_len}; "
                f"have {len(ids)} tokens but need at least {chunk}."
            )
        ids = ids[: n_chunks * chunk]
        self.data = torch.tensor(ids, dtype=torch.long).view(n_chunks, chunk)

    def _pack(self, ids: np.ndarray, doc_lengths: np.ndarray) -> None:
        seq_len, multiple = self.args.seq_len, self.args.pad_multiple
        if multiple < 1 or seq_len % multiple != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be a multiple of pad_multiple ({multiple})"
            )
        padded_lengths = -(-doc_lengths // multiple) * multiple
        doc_starts = np.concatenate(([0], np.cumsum(padded_lengths)[:-1]))
        total = int(padded_lengths.sum())
        n_rows = total // seq_len
        if n_rows == 0:
            raise RuntimeError(
                f"Corpus is too small for seq_len={seq_len}; have {total} padded tokens."
            )

        # Where each real token lands in the padded stream, and whether it is
        # its document's last (whose successor is another document).
        offset_in_doc = np.arange(len(ids)) - np.repeat(np.cumsum(doc_lengths) - doc_lengths, doc_lengths)
        dest = np.repeat(doc_starts, doc_lengths) + offset_in_doc
        is_last = offset_in_doc == np.repeat(doc_lengths - 1, doc_lengths)

        input_ids = np.full(total, self.pad_token_id, dtype=np.int64)
        labels = np.full(total, IGNORE_INDEX, dtype=np.int64)
        input_ids[dest] = ids
        labels[dest] = np.where(is_last, IGNORE_INDEX, np.roll(ids, -1))

        # A document part starts at a document start or at a row start.
        stream = np.arange(n_rows * seq_len)
        row_start = stream - stream % seq_len
        doc_start = np.repeat(doc_starts, padded_lengths)[: n_rows * seq_len]
        position_ids = stream - np.maximum(doc_start, row_start)

        # Document parts of each row: the row start plus every document start
        # strictly inside the row.
        inside = doc_starts[(doc_starts % seq_len != 0) & (doc_starts < n_rows * seq_len)]
        row_of = inside // seq_len
        parts_per_row = 1 + np.bincount(row_of, minlength=n_rows)
        self.max_docs = int(parts_per_row.max())
        cu_seqlens = np.full((n_rows, self.max_docs + 1), seq_len, dtype=np.int32)
        cu_seqlens[:, 0] = 0
        # Column of each inside boundary within its row: 1, 2, ... in order.
        first = np.searchsorted(row_of, np.arange(n_rows))
        column = 1 + np.arange(len(inside)) - first[row_of]
        cu_seqlens[row_of, column] = inside % seq_len

        rows = (n_rows, seq_len)
        self.data = torch.from_numpy(input_ids[: n_rows * seq_len].reshape(rows))
        self.labels = torch.from_numpy(labels[: n_rows * seq_len].reshape(rows))
        self.position_ids = torch.from_numpy(position_ids.reshape(rows))
        self.cu_seqlens = torch.from_numpy(cu_seqlens)
        self.num_documents = len(doc_lengths)
        self.parts_per_row = torch.from_numpy(parts_per_row)

    @property
    def packed(self) -> bool:
        return self.args.packed_sequences

    @property
    def vocab_size(self) -> int:
        if self.packed:
            return len(self.tokenizer) + 1
        return self.tokenizer.vocab_size

    @property
    def pad_token_id(self) -> int:
        if self.packed:
            return len(self.tokenizer)
        return self.tokenizer.pad_token_id

    def packing_stats(self) -> dict[str, float]:
        """What the packing did to the corpus: documents per row, padding, masked targets."""
        tokens = self.data.numel()
        return {
            "rows": self.data.size(0),
            "documents": self.num_documents,
            "parts_per_row_mean": self.parts_per_row.double().mean().item(),
            "parts_per_row_max": self.max_docs,
            "padding_fraction": (self.data == self.pad_token_id).sum().item() / tokens,
            "ignored_target_fraction": (self.labels == IGNORE_INDEX).sum().item() / tokens,
        }

    def fingerprint(self) -> int:
        """A 63-bit hash of every tensor an item is built from.

        Every rank builds the dataset itself, and the ranks that share a batch
        (TP, CP) or a data order (DP) must build exactly the same one.
        """
        digest = hashlib.blake2b(digest_size=8)
        tensors = [self.data]
        if self.packed:
            tensors += [self.labels, self.position_ids, self.cu_seqlens]
        for tensor in tensors:
            digest.update(tensor.contiguous().numpy().tobytes())
        return int.from_bytes(digest.digest(), "little") >> 1

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.packed:
            return (
                self.data[idx].clone(),
                self.labels[idx].clone(),
                self.position_ids[idx].clone(),
                self.cu_seqlens[idx].clone(),
            )
        row = self.data[idx]
        input_ids = row[:-1].clone()
        labels = row[1:].clone()
        return input_ids, labels
