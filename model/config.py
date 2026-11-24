"""Configuration for the transformer model (V6: TP + SP + pipeline + MoE).

MoE now composes with sequence parallelism: the :class:`~model.moe.moe_layer.MoELayer`
all-gathers the sequence shards so the experts see whole tokens (see its module
docstring), so ``sequence_parallel`` and ``num_moe_experts`` can be set together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import parallel_state as mpu

# Kept here rather than imported from model.moe.segment_sum: model.moe's
# __init__ pulls in experts, which imports this module, so reaching the other
# way would close an import cycle.
SEGMENT_SUM_BACKENDS = ("torch", "triton_split", "triton_atomic")
MOE_TOKEN_DISPATCHER_TYPES = ("allgather", "alltoall")
MOE_TOKEN_DROP_POLICIES = ("probs", "position")
# How attention reaches the keys and values held by the other CP ranks
# (Megatron's cp_comm_type). "all_gather": gather every rank's K/V first.
# "p2p": pass K/V blocks around the CP ring, overlapping each hop with compute.
CP_COMM_TYPES = ("all_gather", "p2p")
# How the core attention is computed. "math": matmul, softmax, matmul, in
# plain PyTorch ops. "sdpa": PyTorch's fused kernels (flash attention in
# bf16 / fp16, the memory-efficient kernel otherwise), including for every
# block of the CP ring.
ATTENTION_BACKENDS = ("math", "sdpa")


def padded_vocab_size(vocab_size: int, tensor_model_parallel_size: int) -> int:
    """Round vocab up so column-parallel lm_head shards evenly across TP ranks."""
    if tensor_model_parallel_size <= 1:
        return vocab_size
    return math.ceil(vocab_size / tensor_model_parallel_size) * tensor_model_parallel_size


@dataclass
class TransformerConfig:
    vocab_size: int = 10000
    max_seq_len: int = 512
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    pad_token_id: int = 0
    rope_theta: float = 10000.0
    init_std: float = 0.02
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    sequence_parallel: bool = False
    # Experts are split across this many data- or context-parallel ranks (EP is
    # carved out of DP x CP). Expert tensor parallelism always equals
    # tensor_model_parallel_size.
    expert_model_parallel_size: int = 1
    # Every sequence is split across this many ranks, in the load-balanced
    # "zigzag" order: of 2 * cp equal chunks, CP rank r keeps chunks r and
    # 2 * cp - 1 - r. Only attention sees the other ranks' tokens.
    context_parallel_size: int = 1
    cp_comm_type: str = "p2p"
    attention_backend: str = "math"

    # --- Mixture of experts ------------------------------------------------- #
    # When ``num_moe_experts`` is None the model is dense (the original MLP).
    num_moe_experts: int | None = None
    # "allgather": every rank gathers the sequence and runs every expert
    # (chapter 6; EP must be 1). "alltoall": Megatron's MoEAlltoAllTokenDispatcher,
    # tokens travel to the rank that holds their expert.
    moe_token_dispatcher_type: str = "allgather"
    # Whether each expert's fc2 has a bias. None resolves per dispatcher: on for
    # "allgather", off for "alltoall", which multiplies the router probability
    # in *before* fc2 (as Megatron does), where a bias would escape the scaling.
    moe_expert_fc2_bias: bool | None = None
    moe_router_topk: int = 2
    # Hidden size of each expert's FFN. Defaults to ``d_ff`` (set in __post_init__).
    moe_ffn_hidden_size: int | None = None
    moe_router_score_function: str = "softmax"  # "softmax" or "sigmoid"
    moe_router_pre_softmax: bool = False
    moe_aux_loss_coeff: float = 1e-2
    moe_z_loss_coeff: float | None = None
    # Run the whole expert bank as two grouped GEMMs instead of a Python loop
    # over per-expert MLPs. Same math, far fewer kernel launches.
    moe_grouped_gemm: bool = False
    # Which sorted-segment sum backs the per-expert bias gradient. The default
    # is the Triton kernel in model/moe/segment_sum.py that keeps a fixed
    # reduction order (~37x faster than "torch", and bitwise reproducible,
    # unlike "triton_atomic"); it falls back to "torch" wherever Triton cannot
    # run. Only consulted when moe_grouped_gemm is on.
    moe_segment_sum_backend: str = "triton_split"
    # Run the router, the TP routing sync and dispatch/combine through
    # torch.compile, fusing ~60 tiny kernels per layer into a handful.
    moe_compile_routing: bool = False
    # 1 -> every layer is MoE; N -> every Nth layer is MoE (the rest stay dense).
    moe_layer_freq: int = 1
    # Token dropping (Megatron's names). None is dropless. Otherwise each expert
    # takes at most ceil(T * topk / E * factor) of a rank's T tokens; the rest
    # of its tokens are dropped, chosen by moe_token_drop_policy: "probs" keeps
    # the most probable, "position" the earliest. Needs the all-to-all dispatcher.
    moe_expert_capacity_factor: float | None = None
    # Also top every expert up to exactly its capacity with probability-0
    # rows. Every split size is then a constant: no host sync, so the MoE layer
    # can be captured in a CUDA graph.
    moe_pad_expert_input_to_capacity: bool = False
    moe_token_drop_policy: str = "probs"

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        pp = self.pipeline_model_parallel_size
        if pp < 1:
            raise ValueError("pipeline_model_parallel_size must be >= 1")
        if self.num_layers % pp != 0:
            raise ValueError(
                f"num_layers ({self.num_layers}) must be divisible by "
                f"pipeline_model_parallel_size ({pp})"
            )
        if self.d_head % 2 != 0:
            raise ValueError(
                f"RoPE requires even d_head; d_model/num_heads = {self.d_head}"
            )
        tp = self.tensor_model_parallel_size
        if tp < 1:
            raise ValueError("tensor_model_parallel_size must be >= 1")
        if self.d_model % tp != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        if self.num_heads % tp != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )
        if self.d_ff % tp != 0:
            raise ValueError(
                f"d_ff ({self.d_ff}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        self._validate_context_parallel()
        padded = padded_vocab_size(self.vocab_size, tp)
        if padded != self.vocab_size:
            self.vocab_size = padded
        elif self.vocab_size % tp != 0:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )

        if self.num_moe_experts is not None:
            if self.num_moe_experts < 1:
                raise ValueError("num_moe_experts must be >= 1 (or None for a dense model)")
            if self.moe_ffn_hidden_size is None:
                self.moe_ffn_hidden_size = self.d_ff
            if not 1 <= self.moe_router_topk <= self.num_moe_experts:
                raise ValueError(
                    f"moe_router_topk ({self.moe_router_topk}) must be in "
                    f"[1, num_moe_experts ({self.num_moe_experts})]"
                )
            if self.moe_ffn_hidden_size % tp != 0:
                raise ValueError(
                    f"moe_ffn_hidden_size ({self.moe_ffn_hidden_size}) must be divisible "
                    f"by tensor_model_parallel_size ({tp})"
                )
            if self.moe_layer_freq < 1:
                raise ValueError("moe_layer_freq must be >= 1")
            if self.moe_segment_sum_backend not in SEGMENT_SUM_BACKENDS:
                raise ValueError(
                    f"moe_segment_sum_backend ({self.moe_segment_sum_backend!r}) "
                    f"must be one of {SEGMENT_SUM_BACKENDS}"
                )
            self._validate_expert_parallel()
            self._validate_token_dropping()
        elif self.expert_model_parallel_size != 1:
            raise ValueError("expert_model_parallel_size > 1 needs num_moe_experts")

    def _validate_context_parallel(self) -> None:
        cp = self.context_parallel_size
        if cp < 1:
            raise ValueError("context_parallel_size must be >= 1")
        if self.cp_comm_type not in CP_COMM_TYPES:
            raise ValueError(
                f"cp_comm_type ({self.cp_comm_type!r}) must be one of {CP_COMM_TYPES}"
            )
        if self.attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend ({self.attention_backend!r}) must be one of "
                f"{ATTENTION_BACKENDS}"
            )
        if cp == 1:
            return
        if self.max_seq_len % (2 * cp) != 0:
            raise ValueError(
                f"max_seq_len ({self.max_seq_len}) must be divisible by 2 * "
                f"context_parallel_size ({2 * cp}): the zigzag split cuts every "
                "sequence into 2 * cp equal chunks"
            )
        tp = self.tensor_model_parallel_size
        if self.sequence_parallel and (self.max_seq_len // cp) % tp != 0:
            raise ValueError(
                f"max_seq_len / context_parallel_size ({self.max_seq_len // cp}) must be "
                f"divisible by tensor_model_parallel_size ({tp}) under sequence "
                "parallelism, which splits each CP rank's tokens across TP"
            )
        # The ring computes attention a block at a time, so dropout on the
        # attention probabilities would have to be replayed block by block in
        # backward. Not supported, and neither is the hidden dropout, to keep
        # one --dropout knob.
        if self.dropout != 0:
            raise ValueError(
                f"context_parallel_size > 1 needs dropout = 0 (got {self.dropout})"
            )
        # Each CP rank routes its piece of the sequence, and the aux loss
        # needs a CP all-reduce that the fused routing graph cannot contain.
        if self.num_moe_experts is not None and self.moe_compile_routing:
            raise ValueError("moe_compile_routing is not supported with context_parallel_size > 1")

    def _validate_token_dropping(self) -> None:
        if self.moe_pad_expert_input_to_capacity and self.moe_expert_capacity_factor is None:
            raise ValueError("moe_pad_expert_input_to_capacity needs moe_expert_capacity_factor")
        if self.moe_token_drop_policy not in MOE_TOKEN_DROP_POLICIES:
            raise ValueError(
                f"moe_token_drop_policy ({self.moe_token_drop_policy!r}) must be one of "
                f"{MOE_TOKEN_DROP_POLICIES}"
            )
        if self.moe_expert_capacity_factor is None:
            return
        if self.moe_expert_capacity_factor <= 0:
            raise ValueError("moe_expert_capacity_factor must be > 0 (or None for dropless)")
        # The all-gather dispatcher sizes its permutation as num_tokens * topk.
        if self.moe_token_dispatcher_type != "alltoall":
            raise ValueError("moe_expert_capacity_factor needs moe_token_dispatcher_type='alltoall'")

    def _validate_expert_parallel(self) -> None:
        ep = self.expert_model_parallel_size
        dispatcher = self.moe_token_dispatcher_type
        if ep < 1:
            raise ValueError("expert_model_parallel_size must be >= 1")
        if dispatcher not in MOE_TOKEN_DISPATCHER_TYPES:
            raise ValueError(
                f"moe_token_dispatcher_type ({dispatcher!r}) must be one of "
                f"{MOE_TOKEN_DISPATCHER_TYPES}"
            )
        if self.num_moe_experts % ep != 0:
            raise ValueError(
                f"num_moe_experts ({self.num_moe_experts}) must be divisible by "
                f"expert_model_parallel_size ({ep})"
            )
        if ep > 1 and dispatcher != "alltoall":
            raise ValueError(
                "expert_model_parallel_size > 1 needs moe_token_dispatcher_type='alltoall'"
            )
        # The all-to-all dispatcher treats every TP rank's tokens as distinct.
        # Without SP the TP ranks hold the *same* tokens, which would be routed,
        # computed and summed tp times over. Megatron refuses this too.
        if dispatcher == "alltoall" and self.tensor_model_parallel_size > 1 and not self.sequence_parallel:
            raise ValueError(
                "moe_token_dispatcher_type='alltoall' with tensor_model_parallel_size > 1 "
                "needs sequence_parallel"
            )
        # Each TP rank then routes its own sequence shard, and the aux loss
        # needs a TP all-reduce that the fused routing graph cannot contain.
        if dispatcher == "alltoall" and self.tensor_model_parallel_size > 1 and self.moe_compile_routing:
            raise ValueError(
                "moe_compile_routing is not supported with moe_token_dispatcher_type='alltoall' "
                "and tensor_model_parallel_size > 1"
            )
        if self.moe_expert_fc2_bias is None:
            self.moe_expert_fc2_bias = dispatcher == "allgather"
        elif self.moe_expert_fc2_bias and dispatcher == "alltoall":
            raise ValueError(
                "moe_token_dispatcher_type='alltoall' applies the router probability "
                "before fc2, so it cannot scale an fc2 bias: set moe_expert_fc2_bias=False"
            )

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads

    @property
    def num_heads_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.num_heads // tp

    @property
    def d_model_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.d_model // tp

    @property
    def sequence_parallel_enabled(self) -> bool:
        return mpu.sequence_parallel_is_enabled()

    @property
    def num_layers_per_stage(self) -> int:
        """Transformer blocks built on the current pipeline stage."""
        pp = mpu.get_pipeline_model_parallel_world_size()
        return self.num_layers // pp

    def is_moe_layer(self, global_layer_idx: int) -> bool:
        """Whether the layer at ``global_layer_idx`` (0-based) uses experts."""
        if self.num_moe_experts is None:
            return False
        return global_layer_idx % self.moe_layer_freq == 0
