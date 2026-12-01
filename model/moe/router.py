"""Top-k MoE router (the "gate").

The router is a single small linear layer ``logits = x @ W_routerᵀ`` followed by
a top-k selection. It decides, per token, which experts run and with what
combine weight. It is **replicated** across the tensor-parallel group (every TP
rank holds the full gate and, without sequence parallelism, sees identical
tokens, so it produces identical routing) — only the experts themselves are
sharded.

The router also owns the load-balancing machinery: the auxiliary loss and the
optional z-loss. Their gradients are injected during the main backward via
:class:`MoEAuxLossAutoScaler`, so the router learns to spread tokens evenly
without the aux loss ever being added to the scalar training loss.

**Sequence-partitioned routing.** With the all-to-all dispatcher and TP > 1,
the sequence is *not* gathered before the router: each TP rank routes only its
own ``1/tp`` shard of the tokens. The router weight is still replicated, but
three things now span the TP group, as in Megatron:

* the aux loss's per-expert token counts are summed over TP, and its token
  total is ``T_local · tp``. The probability sums stay local, so each rank
  holds the share of the full-sequence loss that comes from its own tokens;
* the z-loss coefficient is divided by ``tp``, turning each rank's mean over
  its shard into its share of the mean over the sequence;
* the router weight is tagged ``sequence_parallel``, so its gradient (a
  partial sum, like a LayerNorm's under SP) is summed over TP.

**Context parallelism.** Each CP rank routes only its piece of every
sequence, so the same holds across CP: the statistics group grows to CP, or
to TP x CP when the tokens are partitioned across TP as well (Megatron's
``tp_cp_group``). The counts are summed over it, the token total is
``T_local`` times its size and the z-loss coefficient is divided by it. The
router weight's CP partial sums need no tagging: CP ranks are weight
replicas, so the DP x CP gradient sum covers them. That sum is divided by
``cp`` like every gradient, which the trainer undoes for the aux losses by
multiplying their backward scale by ``cp`` (see
:class:`~model.moe.moe_utils.MoEAuxLossAutoScaler`).

**Token dropping.** With ``moe_expert_capacity_factor`` each expert keeps at
most ``capacity`` of this rank's tokens, after the top-k; with
``moe_pad_expert_input_to_capacity`` exactly that many (see
:func:`~model.moe.moe_utils.apply_router_token_dropping`).

Trimmed from ``megatron/core/transformer/moe/router.py``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .. import parallel_state as mpu
from ..config import TransformerConfig
from ..nvtx import nvtx_range
from .moe_utils import (
    MoEAuxLossAutoScaler,
    apply_router_token_dropping,
    compiled_route,
    compute_aux_loss_scores,
    get_capacity,
    save_aux_loss_for_logging,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
    z_loss_func,
)


class TopKRouter(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.num_experts = config.num_moe_experts
        self.topk = config.moe_router_topk
        self.score_function = config.moe_router_score_function
        self.use_pre_softmax = config.moe_router_pre_softmax
        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.z_loss_coeff = config.moe_z_loss_coeff

        # Gate weight kept in fp32 for stable routing; replicated on every rank.
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.d_model))
        nn.init.normal_(self.weight, mean=0.0, std=config.init_std)

        self.tp_size = mpu.get_tensor_model_parallel_world_size()
        self.sequence_partitioned = (
            config.moe_token_dispatcher_type == "alltoall" and self.tp_size > 1
        )
        if self.sequence_partitioned:
            self.weight.sequence_parallel = True

        # The ranks whose tokens together make up whole sequences: the aux
        # loss's statistics are summed over them. None when this rank's
        # tokens already are whole sequences. CP is read from the config, not
        # the process groups: a CP = 1 model may run inside a CP > 1 world.
        cp_size = config.context_parallel_size
        if self.sequence_partitioned and cp_size > 1:
            self.stats_group = mpu.get_tensor_and_context_parallel_group()
        elif self.sequence_partitioned:
            self.stats_group = mpu.get_tensor_model_parallel_group()
        elif cp_size > 1:
            self.stats_group = mpu.get_context_parallel_group()
        else:
            self.stats_group = None
        self.stats_group_size = (self.tp_size if self.sequence_partitioned else 1) * cp_size

    def capacity(self, num_tokens: int) -> int | None:
        """Rows per expert from this rank's ``num_tokens`` tokens; ``None`` when dropless."""
        if self.config.moe_expert_capacity_factor is None:
            return None
        return get_capacity(
            num_tokens, self.topk, self.num_experts, self.config.moe_expert_capacity_factor
        )

    def _apply_token_dropping(
        self, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = self.capacity(probs.shape[0])
        if capacity is None:
            return probs, routing_map
        return apply_router_token_dropping(
            probs,
            routing_map,
            capacity,
            self.config.moe_token_drop_policy,
            self.config.moe_pad_expert_input_to_capacity,
        )

    def gating(self, x: torch.Tensor) -> torch.Tensor:
        """Router logits, computed in fp32 regardless of the activation dtype."""
        return F.linear(x.float(), self.weight.float())

    def _apply_z_loss(self, logits: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        if self.z_loss_coeff is not None and self.z_loss_coeff > 0 and self.training:
            if valid is None:
                # This rank's mean over its tokens, as its share of the mean over
                # the whole sequence.
                z_loss = z_loss_func(logits, self.z_loss_coeff / self.stats_group_size)
            else:
                # The ranks hold different numbers of real tokens, so a mean of
                # their means is not the mean: divide this rank's sum by the
                # group's count instead.
                num_valid = valid.sum().float()
                if self.stats_group is not None:
                    dist.all_reduce(num_valid, group=self.stats_group)
                z_loss = z_loss_func(logits, self.z_loss_coeff, valid, num_valid)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
        return logits

    def _apply_aux_loss(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        routing_map: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attach the load-balancing loss's gradient to ``probs``.

        ``probs`` is returned to the MoE layer and used to combine the expert
        outputs, so it is on the path to the model output. Routing the aux-loss
        gradient through it (via the autoscaler) means the aux loss trains the
        gate during the ordinary backward pass.

        With ``valid`` (``False`` for padding) only real tokens count: their
        scores and selections, and their number, which is then read off the
        all-reduced counts (every real token selects ``topk`` experts), so no
        extra all-reduce is needed.
        """
        if not (self.training and self.aux_loss_coeff > 0):
            return probs

        scores, aux_routing_map = compute_aux_loss_scores(
            logits, self.topk, self.score_function, valid
        )
        tokens_per_expert = aux_routing_map.sum(dim=0)
        num_tokens = logits.shape[0]
        sequence_probs = None
        if self.stats_group is not None:
            # One all-reduce carries what the loss needs (the counts) and what
            # only the logged value needs (the probability sums, detached).
            stats = torch.cat([tokens_per_expert.float(), scores.detach().sum(dim=0)])
            dist.all_reduce(stats, group=self.stats_group)
            tokens_per_expert = stats[: self.num_experts]
            sequence_probs = stats[self.num_experts :].unsqueeze(0)
            num_tokens = num_tokens * self.stats_group_size
        if valid is not None:
            num_tokens = tokens_per_expert.sum() / self.topk
        aux_loss = switch_load_balancing_loss_func(
            probs=scores,
            tokens_per_expert=tokens_per_expert,
            total_num_tokens=num_tokens,
            topk=self.topk,
            num_experts=self.num_experts,
            moe_aux_loss_coeff=self.aux_loss_coeff,
        )
        if sequence_probs is None:
            save_aux_loss_for_logging(aux_loss / self.aux_loss_coeff)
        else:
            # This rank's aux_loss is only its tokens' share; log the whole
            # sequence's, as an unpartitioned run would.
            save_aux_loss_for_logging(
                switch_load_balancing_loss_func(
                    probs=sequence_probs,
                    tokens_per_expert=tokens_per_expert,
                    total_num_tokens=num_tokens,
                    topk=self.topk,
                    num_experts=self.num_experts,
                    moe_aux_loss_coeff=1.0,
                )
            )
        probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)
        return probs

    def _forward_compiled(
        self, x: torch.Tensor, valid: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same routing as the eager path, traced into one fused graph."""
        aux_coeff = self.aux_loss_coeff if self.training else 0.0
        z_coeff = (self.z_loss_coeff or 0.0) if self.training else 0.0
        with nvtx_range("route-compiled"):
            probs, routing_map, side_loss, aux_loss_unscaled = compiled_route(
                x,
                self.weight,
                self.topk,
                self.score_function,
                self.use_pre_softmax,
                aux_coeff,
                z_coeff,
                self.capacity(x.shape[0]),
                self.config.moe_token_drop_policy,
                self.config.moe_pad_expert_input_to_capacity,
                valid,
            )
        if aux_loss_unscaled is not None:
            save_aux_loss_for_logging(aux_loss_unscaled)
        if side_loss is not None:
            probs = MoEAuxLossAutoScaler.apply(probs, side_loss)
        return probs, routing_map

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route a ``(num_tokens, d_model)`` batch of tokens.

        Returns ``(probs, routing_map)`` both shaped ``(num_tokens, num_experts)``:
        the sparse combine weights and the boolean expert-selection mask.

        ``padding_mask`` (``(num_tokens,)``, ``True`` for padding) keeps the
        padding of a packed batch out of the aux loss and the z-loss. Padding
        is still routed, and takes expert capacity, as in Megatron.
        """
        valid = None if padding_mask is None else ~padding_mask
        if self.config.moe_compile_routing:
            return self._forward_compiled(x, valid)
        with nvtx_range("gating"):
            logits = self.gating(x)
        with nvtx_range("z-loss"):
            logits = self._apply_z_loss(logits, valid)
        with nvtx_range("topk"):
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.use_pre_softmax,
                score_function=self.score_function,
            )
        with nvtx_range("token-dropping"):
            probs, routing_map = self._apply_token_dropping(probs, routing_map)
        # The aux loss recomputes its routing from the logits, so it sees every
        # token's choice, dropped or not (as in Megatron).
        with nvtx_range("aux-loss"):
            probs = self._apply_aux_loss(probs, logits, routing_map, valid)
        return probs, routing_map
