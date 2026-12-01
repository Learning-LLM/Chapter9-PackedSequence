"""The document structure of a packed batch (Megatron's ``PackedSeqParams``).

A packed row holds several documents end to end. Attention, positions and
targets all stop at a document boundary; the targets are already masked by the
dataset, and this object carries the other two into the model:

* ``cu_seqlens`` — ``(B, max_docs + 1)`` int32, each **full** row's document
  boundaries ``[0, …, S]``, padded to a fixed width by repeating ``S``
  (zero-length "ghost" documents), so every batch has the same shapes;
* ``position_ids`` — ``(B, S / cp)``, the positions of the tokens this rank
  holds, restarting at 0 in every document, which is what RoPE rotates by.

Under context parallelism every document is split in zigzag order
(:func:`~model.context_parallel.packed_zigzag_indices`): CP rank ``r`` holds
chunks ``r`` and ``2·cp − 1 − r`` of each, so each document contributes
``1 / cp`` of its tokens to every rank, and this rank's boundaries are
``cu_seqlens / cp``.

Megatron flattens the batch to ``(1, B·S)`` before the model. Here the model
keeps ``(B, S / cp)`` and only the varlen kernels see the flattened view,
through :attr:`cu_seqlens_flat`. Everything is derived on the device with
static shapes: nothing is read back to the host, so a step can be captured in
a CUDA graph and replayed with another batch's boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

from .context_parallel import packed_zigzag_indices


@dataclass
class PackedSeqParams:
    cu_seqlens: torch.Tensor
    position_ids: torch.Tensor
    context_parallel_size: int = 1
    context_parallel_rank: int = 0

    @property
    def max_seqlen(self) -> int:
        """A static bound on any document's length on this rank: the local row length.

        Megatron reads the true maximum with ``.item()`` every step, a host
        sync. The kernels only use the bound to size their launch grid.
        """
        return self.position_ids.size(1)

    @cached_property
    def local_cu_seqlens(self) -> torch.Tensor:
        """``(B, max_docs + 1)``: the boundaries of this rank's tokens, ``cu_seqlens / cp``."""
        return self.cu_seqlens // self.context_parallel_size

    @cached_property
    def cu_seqlens_flat(self) -> torch.Tensor:
        """This rank's boundaries over its flattened ``B · S/cp`` tokens: row ``b``'s offset by ``b · S/cp``.

        ``B · max_docs + 1`` entries. A row's ghost documents land on the next
        row's start and stay zero-length.
        """
        batch, seq_len = self.position_ids.shape
        cu = self.local_cu_seqlens
        offsets = torch.arange(batch, dtype=cu.dtype, device=cu.device)
        starts = (cu[:, :-1] + offsets.unsqueeze(1) * seq_len).reshape(-1)
        end = torch.full((1,), batch * seq_len, dtype=starts.dtype, device=starts.device)
        return torch.cat((starts, end))

    def global_indices(self, cp_rank: int | None = None) -> torch.Tensor:
        """``(B, S / cp)``: where CP rank ``cp_rank``'s tokens sit in the full row (default: this rank)."""
        rank = self.context_parallel_rank if cp_rank is None else cp_rank
        cp = self.context_parallel_size
        return packed_zigzag_indices(self.cu_seqlens, self.position_ids.size(1) * cp, cp, rank)

    def key_indices(self) -> torch.Tensor:
        """``(B, S)``: the full-row index of every key, in the order ``all_gather`` returns them.

        Every rank's tokens, in CP-rank order, each rank's in its own zigzag
        order. At CP = 1, simply ``0 … S − 1``.
        """
        return torch.cat([self.global_indices(r) for r in range(self.context_parallel_size)], dim=1)

    def attention_mask(self) -> torch.Tensor:
        """``(B, 1, S / cp, S)`` bool, ``True`` where a query may attend: same document, not later.

        This rank's queries against every key of the row, in the order of
        :meth:`key_indices`, compared by their full-row index. At CP = 1 it
        is ``(B, 1, S, S)``.
        """
        queries = self.global_indices()
        keys = self.key_indices()
        boundaries = self.cu_seqlens[:, 1:].long().contiguous()
        # Document i holds the indices t with cu[i] <= t < cu[i + 1]: i is the
        # number of interior boundaries at or before t.
        query_doc = torch.searchsorted(boundaries, queries.contiguous(), right=True)
        key_doc = torch.searchsorted(boundaries, keys.contiguous(), right=True)
        visible = (query_doc.unsqueeze(2) == key_doc.unsqueeze(1)) & (
            keys.unsqueeze(1) <= queries.unsqueeze(2)
        )
        return visible.unsqueeze(1)
