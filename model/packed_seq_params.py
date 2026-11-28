"""The document structure of a packed batch (Megatron's ``PackedSeqParams``).

A packed row holds several documents end to end. Attention, positions and
targets all stop at a document boundary; the targets are already masked by the
dataset, and this object carries the other two into the model:

* ``cu_seqlens`` — ``(B, max_docs + 1)`` int32, each row's document boundaries
  ``[0, …, S]``, padded to a fixed width by repeating ``S`` (zero-length
  "ghost" documents), so every batch has the same shapes;
* ``position_ids`` — ``(B, S)``, restarting at 0 in every document, which is
  what RoPE rotates by.

Megatron flattens the batch to ``(1, B·S)`` before the model. Here the model
keeps ``(B, S)`` and only the varlen kernels see the flattened view, through
:attr:`cu_seqlens_flat`. Everything is derived on the device with static
shapes: nothing is read back to the host, so a step can be captured in a CUDA
graph and replayed with another batch's boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch


@dataclass
class PackedSeqParams:
    cu_seqlens: torch.Tensor
    position_ids: torch.Tensor

    @property
    def max_seqlen(self) -> int:
        """A static bound on any document's length: the row length.

        Megatron reads the true maximum with ``.item()`` every step, a host
        sync. The kernels only use the bound to size their launch grid.
        """
        return self.position_ids.size(1)

    @cached_property
    def cu_seqlens_flat(self) -> torch.Tensor:
        """Boundaries over the flattened ``(B·S)`` tokens: row ``b``'s, offset by ``b·S``.

        ``B · max_docs + 1`` entries. A row's ghost documents land on the next
        row's start and stay zero-length.
        """
        batch, seq_len = self.position_ids.shape
        offsets = torch.arange(batch, dtype=self.cu_seqlens.dtype, device=self.cu_seqlens.device)
        starts = (self.cu_seqlens[:, :-1] + offsets.unsqueeze(1) * seq_len).reshape(-1)
        end = torch.full((1,), batch * seq_len, dtype=starts.dtype, device=starts.device)
        return torch.cat((starts, end))

    @cached_property
    def document_ids(self) -> torch.Tensor:
        """``(B, S)``: the index of each token's document within its row."""
        batch, seq_len = self.position_ids.shape
        tokens = torch.arange(seq_len, dtype=self.cu_seqlens.dtype, device=self.cu_seqlens.device)
        # Document i holds the tokens t with cu[i] <= t < cu[i + 1]: i is the
        # number of interior boundaries at or before t.
        return torch.searchsorted(
            self.cu_seqlens[:, 1:].contiguous(), tokens.expand(batch, -1).contiguous(), right=True
        )

    def attention_mask(self) -> torch.Tensor:
        """``(B, 1, S, S)`` bool, ``True`` where a query may attend: same document, not later."""
        seq_len = self.position_ids.size(1)
        doc = self.document_ids
        same_document = doc.unsqueeze(2) == doc.unsqueeze(1)
        causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=doc.device).tril()
        return (same_document & causal).unsqueeze(1)
