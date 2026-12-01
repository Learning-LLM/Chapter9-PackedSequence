"""Multi-GPU training with tensor parallelism and optional sequence parallelism.

Single GPU (chapter-1 behaviour):
    python -m train.train --num-steps 1000 --batch-size 8

8 GPUs, TP=2, DP=4 (same micro-batch on ranks [0,1], [2,3], …):
    torchrun --standalone --nproc_per_node=8 -m train.train \\
        --tensor-model-parallel-size 2 --num-steps 1000 --batch-size 8

Enable sequence parallelism (requires TP > 1):
    torchrun --standalone --nproc_per_node=8 -m train.train \\
        --tensor-model-parallel-size 2 --sequence-parallel \\
        --num-steps 1000 --batch-size 8
"""

from __future__ import annotations

import argparse
import os

# Serialize GPU work queues so pipeline p2p and the parallel collectives keep a
# deterministic order on the NCCL streams (Megatron sets this too). Must be set
# before any CUDA / process-group initialization.
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

import torch

from model.config import (
    ATTENTION_BACKENDS,
    CP_COMM_TYPES,
    MOE_TOKEN_DISPATCHER_TYPES,
    MOE_TOKEN_DROP_POLICIES,
    SEGMENT_SUM_BACKENDS,
    TransformerConfig,
)
from model.nvtx import set_nvtx_enabled
from model.random import model_parallel_manual_seed
from model.transformer import Transformer

from .dataset import DatasetArgs, PackedTextDataset
from .distributed import (
    DEFAULT_GRAD_BUCKET_SIZE_MB,
    GRAD_SYNC_IMPLS,
    GRAD_SYNC_OVERLAP_IMPLS,
    cleanup,
    get_local_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    setup,
    verify_dataset_consistency,
)
from .trainer import TrainArgs, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-name", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument(
        "--packed-sequences",
        action="store_true",
        help="Keep documents (corpus rows) independent inside a packed sequence: "
        "attention, positions and targets stop at document boundaries "
        "(Megatron's --reset-position-ids --reset-attention-mask --eod-mask-loss, "
        "or --dataloader-inter-document-masking).",
    )
    parser.add_argument(
        "--packed-seq-pad-multiple",
        type=int,
        default=None,
        help="Pad every document to a multiple of this. Defaults to 2 x "
        "--context-parallel-size (1 without CP), the per-document zigzag "
        "split's divisibility rule; set it explicitly to compare runs at "
        "different CP sizes on the same data.",
    )

    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument(
        "--tensor-model-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs that split each layer's weight tensors.",
    )
    parser.add_argument(
        "--pipeline-model-parallel-size",
        type=int,
        default=1,
        help="Number of pipeline stages the model's layers are split across.",
    )
    parser.add_argument(
        "--num-microbatches",
        type=int,
        default=1,
        help="Micro-batches per optimizer step (the pipeline depth to fill). "
        "Should be >= pipeline-model-parallel-size for good utilization.",
    )
    parser.add_argument(
        "--sequence-parallel",
        action="store_true",
        help="Shard activations along sequence inside each TP group (requires TP > 1).",
    )
    parser.add_argument(
        "--context-parallel-size",
        type=int,
        default=1,
        help="Split each sequence across this many ranks (zigzag, so causal "
        "attention work is balanced). --seq-len must be divisible by 2 x this, "
        "and --dropout must be 0.",
    )
    parser.add_argument(
        "--cp-comm-type",
        choices=CP_COMM_TYPES,
        default="p2p",
        help="How attention reaches the other CP ranks' keys and values. "
        "'all_gather': gather them all, then attend (reference). 'p2p': pass "
        "them around a ring, overlapping each transfer with a block of "
        "attention (ring attention; O(S/cp) K/V memory per rank).",
    )
    parser.add_argument(
        "--attention-backend",
        choices=ATTENTION_BACKENDS,
        default="math",
        help="'math': matmul, softmax, matmul in plain PyTorch ops (materializes "
        "the S x S scores). 'sdpa': PyTorch's fused kernels (flash attention in "
        "bf16, memory-efficient attention in fp32), also for every block of the "
        "CP ring.",
    )

    # --- Mixture of experts ------------------------------------------------- #
    parser.add_argument(
        "--num-moe-experts",
        type=int,
        default=None,
        help="Number of experts per MoE layer. Omit for a dense (MLP) model.",
    )
    parser.add_argument(
        "--expert-model-parallel-size",
        type=int,
        default=1,
        help="Split each MoE layer's experts across this many data-parallel "
        "(or context-parallel) ranks, which exchange tokens with an all-to-all. "
        "Must divide both --num-moe-experts and DP x CP. Needs "
        "--moe-token-dispatcher-type alltoall.",
    )
    parser.add_argument(
        "--moe-token-dispatcher-type",
        choices=MOE_TOKEN_DISPATCHER_TYPES,
        default="allgather",
        help="'allgather': gather the sequence and run every expert on every "
        "rank (expert parallelism 1 only). 'alltoall': send each token to the "
        "rank holding its expert (Megatron's MoEAlltoAllTokenDispatcher); "
        "with tensor parallelism it needs --sequence-parallel.",
    )
    parser.add_argument(
        "--moe-expert-fc2-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Give each expert's fc2 a bias. Defaults to on for 'allgather' and "
        "off for 'alltoall', which cannot have one (it applies the router "
        "probability before fc2).",
    )
    parser.add_argument(
        "--moe-router-topk",
        type=int,
        default=2,
        help="Experts each token is routed to.",
    )
    parser.add_argument(
        "--moe-expert-capacity-factor",
        type=float,
        default=None,
        help="Drop tokens: each expert takes at most "
        "ceil(tokens * topk / experts * factor) of a rank's tokens. Omit for "
        "dropless. Needs --moe-token-dispatcher-type alltoall.",
    )
    parser.add_argument(
        "--moe-pad-expert-input-to-capacity",
        action="store_true",
        help="Also pad every expert to exactly its capacity with probability-0 "
        "rows, so every split size is a constant: no host sync, and "
        "--cuda-graph works with expert and tensor parallelism.",
    )
    parser.add_argument(
        "--moe-token-drop-policy",
        choices=MOE_TOKEN_DROP_POLICIES,
        default="probs",
        help="Which of an over-capacity expert's tokens to keep: the most "
        "probable ('probs') or the earliest ('position').",
    )
    parser.add_argument(
        "--moe-ffn-hidden-size",
        type=int,
        default=None,
        help="FFN hidden size of each expert (defaults to --d-ff).",
    )
    parser.add_argument(
        "--moe-router-score-function",
        choices=["softmax", "sigmoid"],
        default="softmax",
        help="Score function applied to router logits.",
    )
    parser.add_argument(
        "--moe-router-pre-softmax",
        action="store_true",
        help="Softmax over all experts before top-k (vs. over the top-k only).",
    )
    parser.add_argument(
        "--moe-aux-loss-coeff",
        type=float,
        default=1e-2,
        help="Load-balancing auxiliary loss coefficient (0 disables it).",
    )
    parser.add_argument(
        "--moe-z-loss-coeff",
        type=float,
        default=None,
        help="Router z-loss coefficient (None disables it).",
    )
    parser.add_argument(
        "--moe-layer-freq",
        type=int,
        default=1,
        help="1 = every layer is MoE; N = every Nth layer is MoE.",
    )
    parser.add_argument(
        "--moe-grouped-gemm",
        action="store_true",
        help="Run the expert bank as two grouped GEMMs instead of a Python "
        "loop over per-expert MLPs (same math, far fewer kernel launches).",
    )
    parser.add_argument(
        "--moe-segment-sum-backend",
        choices=SEGMENT_SUM_BACKENDS,
        default="triton_split",
        help="Which sorted-segment sum computes the per-expert bias gradient "
        "under --moe-grouped-gemm. The Triton kernels are ~37x faster than "
        "'torch' (torch.segment_reduce) and fall back to it wherever Triton "
        "cannot run; 'triton_split' is the one that stays bitwise "
        "reproducible.",
    )
    parser.add_argument(
        "--moe-compile-routing",
        action="store_true",
        help="torch.compile the router (gate, top-k, aux/z losses), the TP "
        "routing sync and the dispatch/combine permutation, fusing the many "
        "tiny kernels of each into a few. Same math; the first step pays the "
        "compile time.",
    )

    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Per-DP-rank micro-batch size. Global batch = "
        "batch_size * num_microbatches * data_parallel_size.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--grad-sync-impl",
        choices=GRAD_SYNC_IMPLS,
        default="serial",
        help="How to issue the data-parallel gradient all-reduce. All choices "
        "compute the same gradients and differ only in the number, size and "
        "placement of the collectives; 'serial' is the one-all-reduce-per-tensor "
        "reference. Use tools/check_grad_sync.py to A/B them.",
    )
    parser.add_argument(
        "--grad-bucket-size-mb",
        type=int,
        default=DEFAULT_GRAD_BUCKET_SIZE_MB,
        help="Flat-buffer size for the bucketing grad-sync impls. Larger "
        "buckets use the wire more efficiently; smaller ones leave more "
        "collectives to overlap with backward. Ignored by 'serial' and "
        "'coalesced'.",
    )
    parser.add_argument(
        "--clip-from-buckets",
        action="store_true",
        help="Take the gradient-clipping norm over the flat gradient buckets "
        "instead of over every parameter. Requires a --grad-sync-impl whose "
        "buckets own the gradients ('bucketed-views' and later); falls back to "
        "the stock clip otherwise.",
    )
    parser.add_argument(
        "--fused-optimizer",
        action="store_true",
        help="Use AdamW's fused CUDA kernel (one launch for the whole update) "
        "instead of the default foreach path.",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture forward + loss + backward as one CUDA graph and replay it "
        "every step (gradient sync and the optimizer stay eager). Needs static "
        "shapes and no host syncs inside the step: pp=1, dropout 0, bf16, a grad "
        "sync that does not fire from backward hooks, and for MoE "
        "--moe-grouped-gemm plus --moe-compile-routing (all-gather dispatcher, "
        "CP = 1 only) or, with TP or EP > 1, drop-and-pad (all-to-all dispatcher).",
    )
    parser.add_argument(
        "--cuda-graph-warmup-steps",
        type=int,
        default=3,
        help="Eager training steps before the capture (compiles, autotunes and "
        "creates the NCCL communicators, none of which may happen mid-capture).",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    parser.add_argument(
        "--no-nvtx",
        action="store_true",
        help="Disable NVTX range annotations (train-step / attention / MoE phases). "
        "They are on by default and cost a no-op call when not profiling.",
    )
    parser.add_argument(
        "--profile-start-step",
        type=int,
        default=None,
        help="Start CUDA profiler collection immediately before this 1-based step.",
    )
    parser.add_argument(
        "--profile-stop-step",
        type=int,
        default=None,
        help="Stop CUDA profiler collection immediately after this 1-based step "
        "(defaults to the start step).",
    )
    parser.add_argument(
        "--profile-ranks",
        type=int,
        nargs="+",
        default=None,
        metavar="RANK",
        help="Global ranks that emit profiler data, for example "
        "'--profile-ranks 0' or '--profile-ranks 0 2'. "
        "All ranks still synchronize at the capture boundaries.",
    )

    return parser.parse_args()


def _check_cuda_graph_args(args: argparse.Namespace) -> None:
    """Refuse configurations that would sync, branch or reshape inside the capture."""
    problems = []
    if not torch.cuda.is_available():
        problems.append("it needs CUDA")
    if args.pipeline_model_parallel_size > 1:
        problems.append("the pipeline schedule is not captured (needs pp=1)")
    if args.dropout > 0:
        problems.append(
            "dropout's RNG would be frozen at capture, and the TP RNG tracker swaps "
            "generator states on the host (needs --dropout 0)"
        )
    if not args.no_amp and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        problems.append("fp16 AMP's GradScaler reads its scale on the host (needs bf16)")
    if args.grad_sync_impl in GRAD_SYNC_OVERLAP_IMPLS:
        problems.append(
            f"--grad-sync-impl {args.grad_sync_impl} fires collectives from Python "
            "hooks during backward; a replay would not run the hooks "
            "(use serial, coalesced, bucketed or bucketed-views)"
        )
    if args.num_moe_experts is not None and not args.moe_grouped_gemm:
        problems.append(
            "the sequential expert loop copies tokens_per_expert to the host "
            "(needs --moe-grouped-gemm)"
        )
    if (
        args.num_moe_experts is not None
        and args.moe_token_dispatcher_type == "allgather"
        and not args.moe_compile_routing
    ):
        problems.append(
            "the eager all-gather dispatcher's unpermute has a data-dependent shape "
            "(masked_select) ("
            + (
                "needs --moe-compile-routing, which CP does not support: use "
                "--moe-token-dispatcher-type alltoall"
                if args.context_parallel_size > 1
                else "needs --moe-compile-routing"
            )
            + ")"
        )
    if args.moe_token_dispatcher_type == "alltoall" and not args.moe_pad_expert_input_to_capacity:
        if args.moe_expert_capacity_factor is not None:
            problems.append(
                "dropping without padding leaves a data-dependent row count, read on "
                "the host in every MoE layer (add --moe-pad-expert-input-to-capacity)"
            )
        elif args.expert_model_parallel_size > 1 or args.tensor_model_parallel_size > 1:
            problems.append(
                "the dropless all-to-all dispatcher copies its split sizes to the host "
                "in every MoE layer, which a capture cannot contain (use drop-and-pad: "
                "--moe-expert-capacity-factor with --moe-pad-expert-input-to-capacity)"
            )
    if args.cuda_graph_warmup_steps < 1:
        problems.append("--cuda-graph-warmup-steps must be at least 1")
    if problems:
        raise SystemExit("--cuda-graph: " + "; ".join(problems))


def _check_context_parallel_args(args: argparse.Namespace) -> None:
    """Refuse CP configurations up front, before the dataset is tokenized.

    TransformerConfig checks the same shape rules; repeating them here only
    moves the failure ahead of setup() and the data load.
    """
    cp = args.context_parallel_size
    problems = []
    if args.seq_len % (2 * cp) != 0:
        problems.append(f"--seq-len ({args.seq_len}) must be divisible by 2 x CP ({2 * cp})")
    elif args.sequence_parallel and (args.seq_len // cp) % args.tensor_model_parallel_size != 0:
        problems.append(
            f"each CP rank's {args.seq_len // cp} tokens must split across "
            f"--tensor-model-parallel-size ({args.tensor_model_parallel_size}) "
            "under --sequence-parallel"
        )
    if args.dropout != 0:
        problems.append(f"needs --dropout 0 (got {args.dropout})")
    if args.num_moe_experts is not None and args.moe_compile_routing:
        problems.append(
            "--moe-compile-routing computes the aux loss's statistics inside one fused "
            "graph, without the all-reduce over CP they need"
        )
    if problems:
        raise SystemExit("--context-parallel-size: " + "; ".join(problems))


def _check_packed_sequence_args(args: argparse.Namespace) -> None:
    """Resolve --packed-seq-pad-multiple and refuse what packing does not support."""
    cp = args.context_parallel_size
    if args.packed_seq_pad_multiple is None:
        args.packed_seq_pad_multiple = 2 * cp if cp > 1 else 1
    multiple = args.packed_seq_pad_multiple
    problems = []
    if multiple < 1:
        problems.append("--packed-seq-pad-multiple must be at least 1")
    elif args.seq_len % multiple != 0:
        problems.append(f"--seq-len ({args.seq_len}) must be a multiple of --packed-seq-pad-multiple ({multiple})")
    if cp > 1 and multiple % (2 * cp) != 0:
        problems.append(
            f"--packed-seq-pad-multiple ({multiple}) must be a multiple of 2 x CP ({2 * cp}): "
            "every document is cut into 2 x CP chunks"
        )
    if args.pipeline_model_parallel_size > 1:
        problems.append("pipeline parallelism is not supported")
    if cp > 1 and args.cp_comm_type != "all_gather":
        problems.append("context parallelism needs --cp-comm-type all_gather (the p2p ring is not supported yet)")
    if args.num_moe_experts is not None:
        problems.append("MoE is not supported yet")
    if args.cuda_graph:
        problems.append("--cuda-graph is not supported yet")
    if args.attention_backend == "sdpa" and args.dropout > 0:
        problems.append(
            "the fused varlen kernels run without dropout (needs --dropout 0, or "
            "--attention-backend math)"
        )
    if problems:
        raise SystemExit("--packed-sequences: " + "; ".join(problems))


def main() -> None:
    args = parse_args()

    set_nvtx_enabled(not args.no_nvtx)

    if args.profile_start_step is not None:
        if args.profile_start_step < 1:
            raise SystemExit("--profile-start-step must be at least 1")
        if args.profile_stop_step is None:
            args.profile_stop_step = args.profile_start_step
        if args.profile_stop_step < args.profile_start_step:
            raise SystemExit("--profile-stop-step must be >= --profile-start-step")
        if args.profile_stop_step > args.num_steps:
            raise SystemExit("--profile-stop-step must be <= --num-steps")
    elif args.profile_stop_step is not None:
        raise SystemExit("--profile-stop-step requires --profile-start-step")

    if args.profile_ranks is not None:
        if args.profile_start_step is None:
            raise SystemExit("--profile-ranks requires --profile-start-step")
        world_size = get_world_size()
        invalid_ranks = sorted(
            {rank for rank in args.profile_ranks if rank < 0 or rank >= world_size}
        )
        if invalid_ranks:
            raise SystemExit(
                f"--profile-ranks contains ranks outside [0, {world_size - 1}]: "
                f"{invalid_ranks}"
            )
        args.profile_ranks = tuple(sorted(set(args.profile_ranks)))

    if args.sequence_parallel and args.tensor_model_parallel_size <= 1:
        raise SystemExit("--sequence-parallel requires --tensor-model-parallel-size > 1")
    if args.sequence_parallel and args.seq_len % args.tensor_model_parallel_size != 0:
        raise SystemExit(
            f"--seq-len ({args.seq_len}) must be divisible by "
            f"--tensor-model-parallel-size ({args.tensor_model_parallel_size}) "
            "when --sequence-parallel is set"
        )
    if args.num_layers % args.pipeline_model_parallel_size != 0:
        raise SystemExit(
            f"--num-layers ({args.num_layers}) must be divisible by "
            f"--pipeline-model-parallel-size ({args.pipeline_model_parallel_size})"
        )

    if args.context_parallel_size > 1:
        _check_context_parallel_args(args)

    if args.packed_sequences:
        _check_packed_sequence_args(args)

    if args.expert_model_parallel_size > 1:
        # GradScaler decides on this rank alone whether a step overflowed. Under
        # EP ranks hold different experts, so they could disagree and skip
        # different steps, and the shared dense weights would diverge.
        if not args.no_amp and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise SystemExit(
                "--expert-model-parallel-size > 1 needs bf16 (or --no-amp): fp16's "
                "GradScaler skips overflowing steps per rank"
            )

    if args.cuda_graph:
        _check_cuda_graph_args(args)

    device = setup(
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        expert_model_parallel_size=args.expert_model_parallel_size,
        context_parallel_size=args.context_parallel_size,
        sequence_parallel=args.sequence_parallel,
    )
    try:
        if is_main_process():
            if is_distributed():
                print(
                    f"Distributed run: world_size={get_world_size()} "
                    f"tp={args.tensor_model_parallel_size} "
                    f"pp={args.pipeline_model_parallel_size} "
                    f"ep={args.expert_model_parallel_size} "
                    f"cp={args.context_parallel_size} "
                    f"sp={args.sequence_parallel} "
                    f"micro_batches={args.num_microbatches} "
                    f"(rank 0 reporting; local_rank={get_local_rank()}, device={device})",
                    flush=True,
                )
            else:
                print(f"Single-process run on device={device}", flush=True)
            if device.type == "cuda":
                print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

        data_args = DatasetArgs(
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            tokenizer_name=args.tokenizer_name,
            cache_dir=args.cache_dir,
            seq_len=args.seq_len,
            packed_sequences=args.packed_sequences,
            pad_multiple=args.packed_seq_pad_multiple or 1,
        )
        dataset = PackedTextDataset(data_args)
        verify_dataset_consistency(dataset.fingerprint(), device)
        if is_main_process():
            print(
                f"Dataset: {len(dataset):,} {'packed' if dataset.packed else 'contiguous'} sequences "
                f"of length {args.seq_len} (vocab={dataset.vocab_size})",
                flush=True,
            )
            if dataset.packed:
                stats = dataset.packing_stats()
                print(
                    f"Packing: {stats['documents']:,} documents, "
                    f"{stats['parts_per_row_mean']:.2f} per row (max {stats['parts_per_row_max']}), "
                    f"padded to multiples of {args.packed_seq_pad_multiple}: "
                    f"{100 * stats['padding_fraction']:.2f}% padding, "
                    f"{100 * stats['ignored_target_fraction']:.2f}% of targets ignored",
                    flush=True,
                )

        config = TransformerConfig(
            vocab_size=dataset.vocab_size,
            max_seq_len=args.seq_len,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            pad_token_id=dataset.pad_token_id,
            rope_theta=args.rope_theta,
            tensor_model_parallel_size=args.tensor_model_parallel_size,
            pipeline_model_parallel_size=args.pipeline_model_parallel_size,
            sequence_parallel=args.sequence_parallel,
            expert_model_parallel_size=args.expert_model_parallel_size,
            context_parallel_size=args.context_parallel_size,
            cp_comm_type=args.cp_comm_type,
            attention_backend=args.attention_backend,
            num_moe_experts=args.num_moe_experts,
            moe_token_dispatcher_type=args.moe_token_dispatcher_type,
            moe_expert_fc2_bias=args.moe_expert_fc2_bias,
            moe_router_topk=args.moe_router_topk,
            moe_ffn_hidden_size=args.moe_ffn_hidden_size,
            moe_router_score_function=args.moe_router_score_function,
            moe_router_pre_softmax=args.moe_router_pre_softmax,
            moe_aux_loss_coeff=args.moe_aux_loss_coeff,
            moe_z_loss_coeff=args.moe_z_loss_coeff,
            moe_layer_freq=args.moe_layer_freq,
            moe_grouped_gemm=args.moe_grouped_gemm,
            moe_segment_sum_backend=args.moe_segment_sum_backend,
            moe_compile_routing=args.moe_compile_routing,
            moe_expert_capacity_factor=args.moe_expert_capacity_factor,
            moe_pad_expert_input_to_capacity=args.moe_pad_expert_input_to_capacity,
            moe_token_drop_policy=args.moe_token_drop_policy,
        )
        if is_main_process() and args.num_moe_experts is not None:
            print(
                f"MoE: {args.num_moe_experts} experts, top-{args.moe_router_topk}, "
                f"every {args.moe_layer_freq} layer(s), "
                f"aux_loss_coeff={args.moe_aux_loss_coeff}, "
                f"dispatcher={args.moe_token_dispatcher_type}, "
                f"ep={args.expert_model_parallel_size} "
                f"({args.num_moe_experts // args.expert_model_parallel_size} local), "
                f"experts={'grouped GEMM' if args.moe_grouped_gemm else 'sequential loop'}"
                + (
                    f", segment_sum={args.moe_segment_sum_backend}"
                    if args.moe_grouped_gemm
                    else ""
                )
                + (", compiled routing" if args.moe_compile_routing else "")
                + (
                    f", capacity_factor={args.moe_expert_capacity_factor} "
                    f"({'drop-and-pad' if args.moe_pad_expert_input_to_capacity else 'drop'}, "
                    f"policy={args.moe_token_drop_policy})"
                    if args.moe_expert_capacity_factor is not None
                    else ", dropless"
                ),
                flush=True,
            )
        if is_main_process() and config.vocab_size != dataset.vocab_size:
            print(
                f"Padded vocab {dataset.vocab_size} -> {config.vocab_size} "
                f"for tensor_model_parallel_size={args.tensor_model_parallel_size}",
                flush=True,
            )
        # Seed BEFORE constructing the model so init is consistent-by-construction:
        # the default stream (same seed on every rank) makes replicated params
        # identical, while sharded weights are drawn under the tp-rank-offset
        # stream inside the TP layers' reset_parameters().
        model_parallel_manual_seed(args.seed)
        model = Transformer(config)
        if is_main_process():
            print(f"Model parameters (local shard): {model.num_parameters():,}", flush=True)

        train_args = TrainArgs(
            output_dir=args.output_dir,
            num_steps=args.num_steps,
            batch_size=args.batch_size,
            num_microbatches=args.num_microbatches,
            seq_len=args.seq_len,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            log_every=args.log_every,
            save_every=args.save_every,
            seed=args.seed,
            use_amp=not args.no_amp,
            grad_sync_impl=args.grad_sync_impl,
            grad_bucket_size_mb=args.grad_bucket_size_mb,
            clip_from_buckets=args.clip_from_buckets,
            fused_optimizer=args.fused_optimizer,
            cuda_graph=args.cuda_graph,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            profile_start_step=args.profile_start_step,
            profile_stop_step=args.profile_stop_step,
            profile_ranks=args.profile_ranks,
        )

        train(model, dataset, train_args, device)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
