"""Decoder-only transformer with RoPE, tensor, sequence, and pipeline parallelism.

The model is **sharded along its depth** across pipeline stages. Each stage owns
``config.num_layers_per_stage`` contiguous transformer blocks. Only the **first**
stage holds the token embedding (``pre_process``); only the **last** stage holds
the final norm and LM head (``post_process``). Intermediate stages receive a
hidden state from the previous stage and emit one to the next.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import parallel_state as mpu
from .config import TransformerConfig
from .context_parallel import all_gather_causal_mask, zigzag_positions
from .mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from .nvtx import nvtx_range
from .packed_seq_params import PackedSeqParams
from .rotary_embedding import RotaryEmbedding
from .tp_layers import ColumnParallelLinear, SequenceParallelLayerNorm
from .transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        pre_process: bool | None = None,
        post_process: bool | None = None,
    ) -> None:
        super().__init__()
        self.config = config

        # Which pipeline stage are we? First stage embeds tokens, last produces logits.
        if pre_process is None:
            pre_process = mpu.is_pipeline_first_stage()
        if post_process is None:
            post_process = mpu.is_pipeline_last_stage()
        self.pre_process = pre_process
        self.post_process = post_process

        # Hidden state received from the previous pipeline stage (set each step).
        self.input_tensor: torch.Tensor | None = None

        # Under CP every stage holds this rank's zigzag S/cp tokens. The
        # per-position tables (RoPE rows, the all-gather mask) depend only on
        # the sequence length, so they are built once per length and device
        # rather than every step: kept off the module's buffers so they never
        # reach a state_dict.
        self.context_parallel_size = config.context_parallel_size
        self._cp_tables: dict[tuple[int, torch.device], tuple[torch.Tensor, ...]] = {}

        # RoPE tables are cheap and needed on every stage (for attention).
        self.rotary = RotaryEmbedding(
            d_head=config.d_head,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        if self.pre_process:
            self.token_embedding = nn.Embedding(
                config.vocab_size, config.d_model, padding_idx=config.pad_token_id
            )
            self.embed_dropout = nn.Dropout(config.dropout)

        # This stage owns a contiguous slice of the global layer stack; offset by
        # the pipeline rank so MoE-layer placement (config.is_moe_layer) is
        # computed against the *global* layer index.
        layer_offset = mpu.get_pipeline_model_parallel_rank() * config.num_layers_per_stage
        # Kept for profiling labels, so a range reads "layer 5" (global index)
        # rather than "layer 1" (this stage's index).
        self.layer_offset = layer_offset
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config,
                    is_moe=config.is_moe_layer(layer_offset + i),
                )
                for i in range(config.num_layers_per_stage)
            ]
        )

        if self.post_process:
            self.final_norm = SequenceParallelLayerNorm(config.d_model)
            self.lm_head = ColumnParallelLinear(
                config.d_model,
                config.vocab_size,
                bias=False,
                gather_output=True,
            )

        self.apply(self._init_weights)

    def set_input_tensor(self, input_tensor: torch.Tensor | None) -> None:
        """Stash the hidden state received from the previous pipeline stage.

        The pipeline schedule calls this before ``forward()`` on every
        non-first stage; the tensor becomes the block stack's input.
        """
        self.input_tensor = input_tensor

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask.unsqueeze(0).unsqueeze(0)

    def _context_parallel_tables(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(cos, sin, attn_mask)`` for this CP rank's tokens of a ``seq_len`` sequence.

        RoPE rotates by a token's position in the *full* sequence, so the
        rows are picked from the full table at this rank's zigzag positions
        (Megatron's ``get_pos_emb_on_this_cp_rank``). The mask is for
        ``all_gather`` only; ring attention derives causality from the layout.
        """
        key = (seq_len, device)
        if key not in self._cp_tables:
            cp_size = self.context_parallel_size
            cp_rank = mpu.get_context_parallel_rank()
            positions = zigzag_positions(seq_len, cp_size, cp_rank, device)
            cos, sin = self.rotary(seq_len)
            mask = (
                all_gather_causal_mask(seq_len, cp_size, cp_rank, device)
                if self.config.cp_comm_type == "all_gather"
                else None
            )
            if mask is not None and self.config.attention_backend == "sdpa":
                mask = mask == 0  # SDPA's boolean form: True where a query may attend

            self._cp_tables[key] = (cos[positions], sin[positions], mask)
        return self._cp_tables[key]

    def _maybe_shard_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.sequence_parallel_enabled:
            # Replicated embedding output — split, do not sum across TP ranks.
            return scatter_to_sequence_parallel_region(x)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """Run this stage's slice of the model.

        * First stage: embed ``input_ids`` (and optionally scatter the sequence).
        * Other stages: start from ``self.input_tensor`` (received over p2p).

        ``input_ids`` is passed to every stage but only used for the embedding
        (first stage) and for deriving ``seq_len`` / device / the causal mask.

        Under context parallelism ``input_ids`` is this CP rank's zigzag piece
        (see :func:`~model.context_parallel.get_batch_on_this_cp_rank`), and
        the logits returned are for those tokens only.

        With ``packed_seq_params`` every row holds several documents, which
        stay independent: RoPE rotates by the per-document ``position_ids``,
        and attention stays inside each document. Tokens equal to
        ``pad_token_id`` are padding, which the MoE router leaves out of its
        losses.
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device
        if self.context_parallel_size > 1 and attention_mask is not None:
            raise NotImplementedError("a padding attention_mask is not supported under context parallelism")
        if packed_seq_params is not None:
            if attention_mask is not None:
                raise ValueError("packed sequences take no padding attention_mask")
            if packed_seq_params.context_parallel_size != self.context_parallel_size:
                raise ValueError(
                    f"the packed batch is split for CP {packed_seq_params.context_parallel_size}, "
                    f"the model runs CP {self.context_parallel_size}"
                )
        if self.pre_process:
            with nvtx_range("embedding"):
                x = self.token_embedding(input_ids)
                x = self.embed_dropout(x)
                x = self._maybe_shard_sequence(x)
        else:
            assert self.input_tensor is not None, "non-first stage needs set_input_tensor()"
            x = self.input_tensor

        with nvtx_range("rotary+mask"):
            if packed_seq_params is not None:
                # This rank's tokens' positions: split with the tokens under CP.
                cos, sin = self.rotary.at(packed_seq_params.position_ids)
                attn_mask = None
                # None for the p2p ring, which builds its own per block.
                ring = self.context_parallel_size > 1 and self.config.cp_comm_type == "p2p"
                if self.config.attention_backend == "math" and not ring:
                    visible = packed_seq_params.attention_mask()
                    attn_mask = torch.zeros(visible.shape, device=device)
                    attn_mask.masked_fill_(~visible, float("-inf"))
                elif self.context_parallel_size > 1 and not ring:
                    # all_gather on the fused kernels: SDPA with the boolean
                    # mask. At CP = 1 the varlen kernels take the boundaries.
                    attn_mask = packed_seq_params.attention_mask()
            elif self.context_parallel_size > 1:
                cos, sin, attn_mask = self._context_parallel_tables(
                    seq_len * self.context_parallel_size, device
                )
            elif self.config.attention_backend == "sdpa":
                cos, sin = self.rotary(seq_len)
                # None: the fused kernels apply the causal mask themselves.
                attn_mask = None
                if attention_mask is not None:
                    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
                    attn_mask = causal & attention_mask.bool()[:, None, None, :]
                    attention_mask = None
            else:
                cos, sin = self.rotary(seq_len)
                attn_mask = self._causal_mask(seq_len, device)
            if attention_mask is not None:
                key_padding = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2)
                key_padding = key_padding.masked_fill(key_padding.bool(), float("-inf"))
                attn_mask = attn_mask + key_padding

        # A packed batch's padding has its own token id; the MoE router keeps
        # it out of its losses. Unpacked, pad_token_id is EOS, a real token.
        padding_mask = None
        if packed_seq_params is not None and self.config.num_moe_experts is not None:
            padding_mask = input_ids == self.config.pad_token_id

        for i, block in enumerate(self.blocks):
            with nvtx_range(f"layer {self.layer_offset + i}"):
                x = block(
                    x, cos=cos, sin=sin, attn_mask=attn_mask,
                    packed_seq_params=packed_seq_params, padding_mask=padding_mask,
                )

        if not self.post_process:
            # Hand the hidden state to the next pipeline stage.
            return x

        with nvtx_range("final-norm"):
            x = self.final_norm(x)
            if self.config.sequence_parallel_enabled:
                x = gather_from_sequence_parallel_region(x)
        with nvtx_range("lm-head"):
            logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedy / top-k sampling (single-process or TP rank 0 with gathered logits)."""
        if self.context_parallel_size > 1:
            raise NotImplementedError("generate() does not support context parallelism")
        self.eval()
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.config.max_seq_len :]
            logits = self.forward(ids)[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, k=top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pre_process:
            n -= self.token_embedding.weight.numel()
        return n

    def parameters_for_sequence_parallel_allreduce(self):
        """Replicated params that need a TP all-reduce when SP is on.

        Each TP rank computes their gradient from its own sequence shard only:
        the LayerNorms, and params tagged ``sequence_parallel`` (Megatron's
        marker; the router, when it routes a sequence shard).
        """
        for module in self.modules():
            is_layer_norm = isinstance(module, SequenceParallelLayerNorm)
            for param in module.parameters(recurse=False):
                if param.requires_grad and (is_layer_norm or getattr(param, "sequence_parallel", False)):
                    yield param
