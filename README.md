# Chapter 8 — Context parallelism

Chapter 7 split the *experts* across GPUs. This chapter splits the
*sequence*. With **context parallelism (CP)** every sequence of a batch is cut
into pieces and each GPU of a CP group holds one piece, for the **whole
network**: the embedding, every LayerNorm, every MLP or MoE layer and the LM
head only ever see this rank's tokens. Attention is the one place a token needs
the others, and there the CP ranks exchange keys and values.

That is what makes long sequences fit. Every activation in the model is
`O(S)` per layer and the unfused attention scores are `O(S²)`; with CP both
shrink by the CP size, without adding a single weight shard. Sequence
parallelism (chapter 5) already split activations along the sequence, but only
*between* the TP collectives: attention and the MLP still saw the full
sequence. CP splits it everywhere.

The design follows Megatron-LM, which in turn hands attention to Transformer
Engine's context-parallel kernels. This chapter writes that attention in
PyTorch instead, and keeps everything else as close to Megatron as possible.

## Contents

- [The phases](#the-phases)
- [How Megatron does it](#how-megatron-does-it)
  - [The zigzag split](#the-zigzag-split)
  - [Component by component](#component-by-component)
  - [Same as Megatron, and different](#same-as-megatron-and-different)
  - [Decisions for this chapter](#decisions-for-this-chapter)
- [Phase 0 — The core-attention seam](#phase-0--the-core-attention-seam)
- [Phase 1 — Process groups and configuration](#phase-1--process-groups-and-configuration)
  - [The rank formula](#the-rank-formula)
  - [Example A: 8 GPUs, TP = 2, CP = 2](#example-a-8-gpus-tp--2-cp--2)
  - [Example B: 8 GPUs, TP = 2, CP = 2, EP = 2](#example-b-8-gpus-tp--2-cp--2-ep--2)
  - [Example C: 8 GPUs, CP = 2, EP = 4](#example-c-8-gpus-cp--2-ep--4)
  - [Example D: 8 GPUs, TP = 2, CP = 2, PP = 2](#example-d-8-gpus-tp--2-cp--2-pp--2)
  - [What each group is for](#what-each-group-is-for)
  - [Configuration](#configuration)
  - [What is not wired up yet](#what-is-not-wired-up-yet)
  - [Checking it yourself](#checking-it-yourself)
- [Phase 2 — The batch, RoPE, loss and gradient sync, with all-gather attention](#phase-2--the-batch-rope-loss-and-gradient-sync-with-all-gather-attention)
  - [Checking it](#checking-it)
- [Phase 3 — Ring attention (`p2p`)](#phase-3--ring-attention-p2p)
  - [Balanced blocks](#balanced-blocks)
  - [Forward: merging blocks](#forward-merging-blocks)
  - [Backward](#backward)
  - [Precision](#precision)
  - [Overlap](#overlap)
  - [Checking it](#checking-it-1)
- [Phase 4 — MoE under context parallelism](#phase-4--moe-under-context-parallelism)
- [Phase 5 — Composition: SP, PP, every grad-sync impl, checkpoints](#phase-5--composition-sp-pp-every-grad-sync-impl-checkpoints)
- [Phase 6 — CUDA graphs](#phase-6--cuda-graphs)
- [Phase 7 — Flash block kernel and long-sequence benchmarks](#phase-7--flash-block-kernel-and-long-sequence-benchmarks)
- [Phase 8 — Documentation](#phase-8--documentation)
- [Background: chapter 7](#background-chapter-7)

---

## The phases

Context parallelism touches more than attention. Once two ranks hold
different tokens of the same sequence, everything that assumed "a rank sees
whole sequences" has to change: the data loader, the positions RoPE rotates
by, the causal mask, the loss average, the gradient all-reduce, the MoE
router's load statistics, and the shapes a CUDA graph or a pipeline stage
expects. The work is split into phases that each end in something testable.

| Phase | What it adds | Status |
| --- | --- | --- |
| [0](#phase-0--the-core-attention-seam) | The core attention (scores, softmax, `@ v`) as its own method, the hook every CP variant plugs into | ✅ done |
| [1](#phase-1--process-groups-and-configuration) | CP, DP × CP and TP × CP process groups; EP carved out of DP × CP; config fields and validation | ✅ done |
| [2](#phase-2--the-batch-rope-loss-and-gradient-sync-with-all-gather-attention) | Zigzag batch split, RoPE positions, loss, gradient sync and logging over DP × CP, with `all_gather` attention as the reference | ✅ done |
| [3](#phase-3--ring-attention-p2p) | `p2p` ring attention: custom forward/backward, load-balanced blocks, communication overlapped with compute | ✅ done |
| [4](#phase-4--moe-under-context-parallelism) | MoE under CP: router statistics over TP × CP, aux-loss scale, EP across CP ranks | ✅ done |
| [5](#phase-5--composition-sp-pp-every-grad-sync-impl-checkpoints) | CP with SP, PP, every grad-sync impl, clipping, verification and checkpoints | dropped (PP out of scope; see section) |
| [6](#phase-6--cuda-graphs) | `--cuda-graph` with CP | ✅ done |
| [7](#phase-7--flash-block-kernel-and-long-sequence-benchmarks) | A flash-attention block kernel, and throughput / memory at long sequence lengths | ✅ done |
| [8](#phase-8--documentation) | `Megatron-CP-Implementation.md`, this README's final form | planned |

---

## How Megatron does it

### The zigzag split

The obvious split — rank 0 takes the first `S/cp` tokens, rank 1 the next,
and so on — is badly unbalanced under a causal mask. Token `i` attends to
`i + 1` keys, so the last rank does almost all of the attention work while the
first rank waits.

Megatron cuts each sequence into `2·cp` equal chunks instead, and gives CP rank
`r` chunks `r` and `2·cp − 1 − r`: one early chunk and its mirror image at the
end. Every rank then has the same amount of attention work.

With `S = 16`:

| CP | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
| --- | --- | --- | --- | --- |
| 2 (chunks of 4) | 0–3, 12–15 | 4–11 | | |
| 4 (chunks of 2) | 0–1, 14–15 | 2–3, 12–13 | 4–5, 10–11 | 6–7, 8–9 |

Counting the query–key pairs a causal mask lets through at CP = 2: a
contiguous split gives rank 0 `1 + 2 + … + 8 = 36` and rank 1
`9 + 10 + … + 16 = 100`. The zigzag split gives both ranks
`(1+2+3+4) + (13+14+15+16) = 68` and `5 + 6 + … + 12 = 68`.

The price is a divisibility rule, `S % (2·cp) == 0`, and the fact that a
rank's tokens are not contiguous, so anything that needs a token's *position*
(RoPE, the causal mask) has to look it up.

### Component by component

| Piece | What Megatron does | Where |
| --- | --- | --- |
| Rank layout | Order `tp-cp-ep-dp-pp`: CP sits just outside TP, so the K/V traffic stays on NVLink | `core/parallel_state.py` |
| Groups | CP; DP × CP (gradient all-reduce, loss average); TP × CP (MoE router); the expert grid is built with `cp = 1`, so **EP is carved out of DP × CP** | `core/parallel_state.py` |
| Data | The loader shards over DP only: all CP ranks of a replica read the same batch. `get_batch_on_this_cp_rank` then keeps chunks `r` and `2cp − 1 − r` of `tokens`, `labels`, `loss_mask`, `position_ids` | `core/utils.py` |
| RoPE | Build the cos/sin table for the full sequence, then `get_pos_emb_on_this_cp_rank` selects the same two chunks | `core/models/common/embeddings/rope_utils.py` |
| Attention | Megatron's own `DotProductAttention` **refuses CP > 1**. `TEDotProductAttention` passes the CP group, its global ranks and a side stream to Transformer Engine, which runs one of `cp_comm_type`: `p2p` (K/V ring, overlapped, the default), `all_gather` (gather K/V first), `a2a` (Ulysses: swap heads for sequence), `a2a+p2p` (hierarchical) | `core/extensions/transformer_engine.py`, `transformer_config.py` |
| Loss | Each CP rank averages the loss over its own tokens | `pretrain_gpt.py`, `pipeline_parallel/schedules.py` |
| Gradients | All-reduce over DP × CP and divide by `dp·cp` — CP ranks are weight replicas, exactly like DP ranks. LayerNorms need no extra TP-style sum: a CP rank's LayerNorm gradient is a partial sum over its tokens, and the DP × CP all-reduce adds the partial sums | `distributed/distributed_data_parallel.py`, `finalize_model_grads.py` |
| MoE router | Per-expert token counts are summed over TP × CP, the token total is `T·tp·cp`, the z-loss coefficient is divided by `tp·cp`, and the aux-loss gradient scale is multiplied by `cp` | `transformer/moe/router.py`, `schedules.py` |
| RNG | No CP offset: CP ranks share every seed, as DP replicas do | `tensor_parallel/random.py`, `training/initialize.py` |
| Grad norm, checkpoints | Nothing new: after the sync, gradients and weights are identical across DP × CP | `optimizer/`, `training/checkpointing.py` |

Newer Megatron also has a `megatron/core/context_parallel/` package for
packed (THD) sequences, dynamic CP group sizes and a "contiguous" layout that
converts to zigzag around attention. None of that is in scope here.

### Same as Megatron, and different

**The same:** the rank order and groups, with EP carved out of DP × CP; the
zigzag split and its divisibility rule; the per-rank mean loss with a DP × CP
gradient average; the router's TP × CP statistics and the `cp`-scaled aux
loss; shared RNG seeds; and the fact that gradient norm, verification and
checkpoints need nothing new.

**Different:**

* **Attention is written in PyTorch**, not delegated to Transformer Engine's
  CUDA kernels. That is most of this chapter.
* **Tensors are `[batch, seq, hidden]`**, not Megatron's `[seq, batch,
  hidden]`, so the split is along dim 1.
* **RoPE positions come from an index buffer built once**, rather than
  Megatron's per-call `torch.tensor(...).cuda(non_blocking=True)`, which a CUDA
  graph capture cannot contain.
* **Only `all_gather` and `p2p`**: no Ulysses `a2a`, no hierarchical
  `a2a+p2p`, no packed sequences, no dynamic CP.

### Decisions for this chapter

* **Attention variants: `all_gather` first, then `p2p`.** `all_gather` is
  simple enough to be obviously right and serves as the reference;
  `p2p` is Megatron's default and the one that scales.
* **Block kernel: plain PyTorch math first, flash later.** The ring needs each
  block's log-sum-exp. Computing it with ordinary matmuls works in any dtype
  and is easy to check; fused kernels through the aten SDPA ops came in
  phase 7 as an optimization (`--attention-backend sdpa`).
* **CP > 1 requires `--dropout 0`.** The ring computes attention a block at a
  time, so attention dropout would have to be replayed block by block in
  backward. Rather than split `--dropout` into attention and hidden dropout,
  CP simply needs it off.
* **RNG matches Megatron.** CP ranks share the default and tensor-parallel
  streams. Initialization must be identical across CP ranks — they hold
  replicas — and it is, because no seed depends on the CP rank. (With dropout
  on, chunk 0 on rank 0 and chunk 1 on rank 1 would draw the same mask, as DP
  replicas already do across samples; with `--dropout 0` the question does not
  arise.)

---

## Phase 0 — The core-attention seam

Everything in attention except one step is **position-wise**: the Q/K/V
projections, RoPE, the head merge and the output projection each act on one
token at a time, so they run unchanged on whichever tokens a rank holds. Only
`softmax(q kᵀ / √d + mask) v` mixes tokens. That is the step context
parallelism has to replace.

This phase moves it into its own method,
[`MultiHeadAttention._core_attention`](model/attention.py), with no change to
the math:

```python
q = apply_rotary_emb(q, cos, sin)
k = apply_rotary_emb(k, cos, sin)

context = self._core_attention(q, k, v, attn_mask)    # the only step that mixes tokens

out = self.out_proj(self._merge_heads(context))
```

`q`, `k`, `v` and the result are `(batch, heads/tp, seq, d_head)`. The
`all_gather` and `p2p` variants of phases 2 and 3 are alternative bodies for
this one method; the projections, RoPE and the TP/SP collectives around it stay
as they are. The tensor-parallel RNG fork for attention dropout moved with it,
unchanged.

**Checking it.** Nothing to run on its own: the forward is the same sequence
of operations as before. Phase 2's equivalence tool compares CP = 1 against
this code path anyway, so a regression here would show up there.

---

## Phase 1 — Process groups and configuration

Context parallelism, like expert parallelism, adds no new kind of weight
shard. CP ranks hold **identical weights** and **different tokens of the same
sequences**. So for everything except attention and data loading they behave
as extra data-parallel ranks, and most of this phase is about keeping two
notions apart that used to be one:

* **DP** — the ranks that read **different batches**. Only the data loader
  cares about this.
* **DP × CP** — the ranks that hold **replicas of the same weights**. The
  gradient all-reduce, the replica consistency check and the loss average care
  about this.

At CP = 1 the two are the same group, which is why the code could get away
with one.

### The rank formula

[`model/parallel_state.py`](model/parallel_state.py) lays ranks out in
Megatron's `tp-cp-dp-pp` order — TP innermost, then CP, then DP, PP outermost:

```
DP   = world / (TP · CP · PP)
rank = pp · (DP · CP · TP) + (dp · CP + cp) · TP + tp
```

CP sits right outside TP because, after TP, it is the most bandwidth-hungry
axis: every attention layer moves keys and values around the CP group, so its
members should be on the same NVLink domain.

**Expert parallelism is now carved out of DP × CP**, not DP. The expert
numbering is Megatron's `tp-ep-dp-pp` with no CP axis, and it reuses the dense
numbering's combined DP × CP slot:

```
EDP  = DP · CP / EP
rank = pp · (DP · CP · TP) + (edp · EP + ep) · TP + tp
so     dp · CP + cp  =  edp · EP + ep
```

At CP = 1 this is chapter 7's `dp = edp · EP + ep` exactly. At CP > 1 an EP
group can run across CP ranks: the two halves of a sequence can hold different
experts and trade tokens with each other. That is what Megatron does, and it is
sound for the same reason EP across DP is — the ranks hold distinct tokens.

All examples use 8 GPUs. In the "Tokens" column, a CP rank's share of each
sequence uses the `S = 16` zigzag table above.

### Example A: 8 GPUs, TP = 2, CP = 2

`--tensor-model-parallel-size 2 --context-parallel-size 2` (so DP = 2)

| Rank | tp | cp | dp | Data shard | Tokens of each sequence | Weights |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0–3, 12–15 | TP half 0 |
| 1 | 1 | 0 | 0 | 0 | 0–3, 12–15 | TP half 1 |
| 2 | 0 | 1 | 0 | 0 | 4–11 | TP half 0 |
| 3 | 1 | 1 | 0 | 0 | 4–11 | TP half 1 |
| 4 | 0 | 0 | 1 | 1 | 0–3, 12–15 | TP half 0 |
| 5 | 1 | 0 | 1 | 1 | 0–3, 12–15 | TP half 1 |
| 6 | 0 | 1 | 1 | 1 | 4–11 | TP half 0 |
| 7 | 1 | 1 | 1 | 1 | 4–11 | TP half 1 |

Ranks 0–3 read the same batch (data shard 0). Ranks 0 and 2 hold the same TP
half and different tokens, so they are a CP pair; ranks 0, 2, 4 and 6 hold the
same TP half of the weights, so they are the gradient all-reduce group.

### Example B: 8 GPUs, TP = 2, CP = 2, EP = 2

Example A plus `--expert-model-parallel-size 2` (EDP = 2·2/2 = 2), with 8
experts per MoE layer.

| Rank | tp | cp | dp | ep | edp | Tokens | Experts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | 0–3, 12–15 | E0–E3 |
| 1 | 1 | 0 | 0 | 0 | 0 | 0–3, 12–15 | E0–E3 |
| 2 | 0 | 1 | 0 | 1 | 0 | 4–11 | E4–E7 |
| 3 | 1 | 1 | 0 | 1 | 0 | 4–11 | E4–E7 |
| 4 | 0 | 0 | 1 | 0 | 1 | 0–3, 12–15 | E0–E3 |
| 5 | 1 | 0 | 1 | 0 | 1 | 0–3, 12–15 | E0–E3 |
| 6 | 0 | 1 | 1 | 1 | 1 | 4–11 | E4–E7 |
| 7 | 1 | 1 | 1 | 1 | 1 | 4–11 | E4–E7 |

Here the EP groups **are** the CP groups (`[0,2] [1,3] [4,6] [5,7]`): within
one batch, the rank holding the early-and-late chunks sends its tokens for
E4–E7 to the rank holding the middle, and vice versa.

### Example C: 8 GPUs, CP = 2, EP = 4

`--context-parallel-size 2 --expert-model-parallel-size 4` (TP = 1, DP = 4,
EDP = 4·2/4 = 2)

| Rank | cp | dp | ep | edp | Data shard | Tokens | Experts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | 0–3, 12–15 | E0–E1 |
| 1 | 1 | 0 | 1 | 0 | 0 | 4–11 | E2–E3 |
| 2 | 0 | 1 | 2 | 0 | 1 | 0–3, 12–15 | E4–E5 |
| 3 | 1 | 1 | 3 | 0 | 1 | 4–11 | E6–E7 |
| 4 | 0 | 2 | 0 | 1 | 2 | 0–3, 12–15 | E0–E1 |
| 5 | 1 | 2 | 1 | 1 | 2 | 4–11 | E2–E3 |
| 6 | 0 | 3 | 2 | 1 | 3 | 0–3, 12–15 | E4–E5 |
| 7 | 1 | 3 | 3 | 1 | 3 | 4–11 | E6–E7 |

Each EP group (`[0,1,2,3] [4,5,6,7]`) spans two CP pairs and two data shards.
The rule EP must satisfy is now that it divides DP × CP (here 8), not DP: with
CP = 4 and DP = 2 on the same 8 GPUs, EP = 4 or 8 would still be allowed.

### Example D: 8 GPUs, TP = 2, CP = 2, PP = 2

`--tensor-model-parallel-size 2 --context-parallel-size 2 --pipeline-model-parallel-size 2`
(DP = 1)

| Rank | tp | cp | pp | Layers | Tokens |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | embedding, first half | 0–3, 12–15 |
| 1 | 1 | 0 | 0 | embedding, first half | 0–3, 12–15 |
| 2 | 0 | 1 | 0 | embedding, first half | 4–11 |
| 3 | 1 | 1 | 0 | embedding, first half | 4–11 |
| 4 | 0 | 0 | 1 | second half, head | 0–3, 12–15 |
| 5 | 1 | 0 | 1 | second half, head | 0–3, 12–15 |
| 6 | 0 | 1 | 1 | second half, head | 4–11 |
| 7 | 1 | 1 | 1 | second half, head | 4–11 |

A pipeline stage hands its CP piece to the same CP piece of the next stage:
the PP groups `[0,4] [1,5] [2,6] [3,7]` keep `cp` fixed.

### What each group is for

The new groups, with their members in Example A and the groups whose meaning
changed:

| Global | "The ranks that…" | Same data? | Same weights? | Used for | Example A |
| --- | --- | --- | --- | --- | --- |
| `_CONTEXT_PARALLEL_GROUP` (CP) | …hold the pieces of the **same sequences** | Same batch, different tokens | Yes | Exchanging K/V in attention (phases 2–3). Listed in CP-rank order, which is the ring's order | `[0,2] [1,3] [4,6] [5,7]` |
| `_DATA_PARALLEL_GROUP` (DP) | …read **different batches** | No | Yes | The data loader's shard index. At CP = 1 also the gradient group | `[0,4] [1,5] [2,6] [3,7]` |
| `_DATA_PARALLEL_GROUP_WITH_CP` (DP × CP) | …hold **replicas of the same weights** | No: different batches or different tokens | Yes | All-reducing dense gradients (divide by `dp·cp`), the consistency check, the loss average (phase 2) | `[0,2,4,6] [1,3,5,7]` |
| `_TENSOR_AND_CONTEXT_PARALLEL_GROUP` (TP × CP) | …together hold **every token of one batch** | Same batch | Same, up to TP shard | The MoE router's per-expert counts and token total (phase 4) | `[0,1,2,3] [4,5,6,7]` |
| `_MODEL_PARALLEL_GROUP` (TP × PP) | …together hold one full dense model | Same tokens | No | The dense grad norm. Unchanged: one group per `(dp, cp)` | `[0,1] [2,3] [4,5] [6,7]` |
| `_EXPERT_DATA_PARALLEL_GROUP` (EDP) | …hold the same experts | No | Yes | The expert gradient all-reduce. At EP = 1 it is now DP × CP | `[0,2,4,6] [1,3,5,7]` |

Group members in all four examples:

| Group | A: TP2 CP2 | B: TP2 CP2 EP2 | C: CP2 EP4 | D: TP2 CP2 PP2 |
| --- | --- | --- | --- | --- |
| TP | `[0,1] [2,3] [4,5] [6,7]` | `[0,1] [2,3] [4,5] [6,7]` | `[0] … [7]` | `[0,1] [2,3] [4,5] [6,7]` |
| CP | `[0,2] [1,3] [4,6] [5,7]` | `[0,2] [1,3] [4,6] [5,7]` | `[0,1] [2,3] [4,5] [6,7]` | `[0,2] [1,3] [4,6] [5,7]` |
| DP | `[0,4] [1,5] [2,6] [3,7]` | `[0,4] [1,5] [2,6] [3,7]` | `[0,2,4,6] [1,3,5,7]` | `[0] … [7]` |
| DP × CP | `[0,2,4,6] [1,3,5,7]` | `[0,2,4,6] [1,3,5,7]` | `[0,1,2,3,4,5,6,7]` | `[0,2] [1,3] [4,6] [5,7]` |
| TP × CP | `[0,1,2,3] [4,5,6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1] [2,3] [4,5] [6,7]` | `[0,1,2,3] [4,5,6,7]` |
| PP | `[0] … [7]` | `[0] … [7]` | `[0] … [7]` | `[0,4] [1,5] [2,6] [3,7]` |
| MP (TP × PP) | `[0,1] [2,3] [4,5] [6,7]` | `[0,1] [2,3] [4,5] [6,7]` | `[0] … [7]` | `[0,1,4,5] [2,3,6,7]` |
| EP | `[0] … [7]` | `[0,2] [1,3] [4,6] [5,7]` | `[0,1,2,3] [4,5,6,7]` | `[0] … [7]` |
| EDP | `[0,2,4,6] [1,3,5,7]` | `[0,4] [1,5] [2,6] [3,7]` | `[0,4] [1,5] [2,6] [3,7]` | `[0,2] [1,3] [4,6] [5,7]` |
| TP × EP | `[0,1] [2,3] [4,5] [6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1] [2,3] [4,5] [6,7]` |
| TP × EP × PP | `[0,1] [2,3] [4,5] [6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1,4,5] [2,3,6,7]` |

**The getters.** Following Megatron, the DP accessors take
`with_context_parallel=False`:

```python
mpu.get_data_parallel_group()                            # DP: the data loader
mpu.get_data_parallel_group(with_context_parallel=True)  # DP x CP: weight replicas
mpu.get_data_parallel_world_size(with_context_parallel=True)  # dp * cp
mpu.get_data_parallel_rank(with_context_parallel=True)        # dp * cp_size + cp
```

The default keeps every existing caller's meaning; each place that should
treat CP ranks as replicas is switched over deliberately in phase 2. Also new:
`get_context_parallel_group / _rank / _world_size / _global_ranks` and
`get_tensor_and_context_parallel_group / _world_size`.

**The startup assertion** that the two numberings describe the same process
becomes `dp · CP + cp == edp · EP + ep`.

### Configuration

[`TransformerConfig`](model/config.py) gains two fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `context_parallel_size` | `1` | Ranks each sequence is split across |
| `cp_comm_type` | `"p2p"` | How attention reaches the other ranks' K/V: `"all_gather"` or `"p2p"` (Megatron's names; listed in `CP_COMM_TYPES`) |
| `attention_backend` | `"math"` | `"math"` or `"sdpa"` (fused kernels; added in [phase 7](#phase-7--flash-block-kernel-and-long-sequence-benchmarks)) |

With `context_parallel_size > 1`, `__post_init__` refuses:

* `max_seq_len % (2·cp) != 0` — the zigzag split needs `2·cp` equal chunks;
* under sequence parallelism, `(max_seq_len / cp) % tp != 0` — SP then splits
  each CP rank's tokens across TP;
* `dropout != 0` — see [the decisions](#decisions-for-this-chapter);
* `moe_compile_routing` (see [phase 4](#phase-4--moe-under-context-parallelism);
  phases 2 and 3 refused MoE altogether).

`initialize_model_parallel` refuses a world size not divisible by
`TP · CP · PP`, and a DP × CP size not divisible by EP.
[`train/distributed.py`](train/distributed.py)'s `setup()` takes
`context_parallel_size` and passes it through.

### What is not wired up yet

At the end of phase 1 there was deliberately **no `--context-parallel-size`
flag**: the gradient sync, the consistency check and the loss logging still
used the DP-only group, and the model still built a full causal mask over
whatever tokens it was given. A CP > 1 run would have trained, but on wrong
gradients and with a wrong attention pattern. Phase 2 adds the flag together
with those fixes.

---

## Phase 2 — The batch, RoPE, loss and gradient sync, with all-gather attention

A CP run that is correct end to end, with the simplest attention that can
be: CP = 2 and CP = 4 reproduce CP = 1's logits, loss and every gradient.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --context-parallel-size 2 --cp-comm-type all_gather --dropout 0 \
    --tensor-model-parallel-size 2 --sequence-parallel --seq-len 256
```

`--cp-comm-type` defaults to `p2p`, Megatron's default, which arrives in
[phase 3](#phase-3--ring-attention-p2p); this phase is about `all_gather`.
`--dropout` defaults to 0.1, which CP refuses. `train.py` checks the CP flags before `setup()` and the dataset
load. Until phases 4 and 6 it also refused MoE and `--cuda-graph` with CP.

**The batch.** [`model/context_parallel.py`](model/context_parallel.py)'s
`get_batch_on_this_cp_rank` keeps chunks `r` and `2cp − 1 − r` of
`input_ids` and `labels`. Labels are shifted *before* the split, so slicing
both with the same index keeps every (input, label) pair together. The CP
ranks of a DP replica load the *same* batch; the `DistributedSampler` keeps
sharding over DP only. The single-stage trainer splits after the batch reaches
the GPU. The pipeline splits in its micro-batch iterator, before the schedule
sees the data, so the first stage (which embeds) and the last (which scores)
hold the same tokens, and stages exchange `(B, S/cp, D)`, or `(B, S/cp/tp, D)`
under SP.

**RoPE and the mask.** Under CP the Transformer receives `S/cp` tokens and
derives the global length `S = local · cp`. RoPE rotates by a token's position
in the full sequence, so the rows of the full cos/sin table are picked at this
rank's zigzag positions (Megatron's `get_pos_emb_on_this_cp_rank`). The
causal mask is `(S/cp, S)`: this rank's queries against every key the
all-gather returns, by real position. Both depend only on `S`, so the
Transformer builds them once per sequence length and device, not every step,
and keeps them out of the `state_dict`. A padding `attention_mask` and
`generate()` are refused at CP > 1.

**`all_gather` attention.** `_core_attention` gathers K and V over the CP
group: stacked, so they travel in one `all_gather_into_tensor`, through an
autograd function whose backward is a `reduce_scatter_tensor` (each rank's K/V
gradient is the sum of what every rank's queries contributed). The gathered
keys come in CP-rank order, each rank's in its own zigzag order, so key `j`
sits at position `key_positions[j]`. Attention does not care about the order,
only about which keys each query sees: query position `p` sees key position
`q` iff `q ≤ p`. With S = 16 and CP = 2, the gathered keys are at positions
`0-3, 12-15, 4-11`. Rank 0's query at position 13 sees `0-3, 12-13, 4-11`;
its query at position 2 sees `0-2` only. No query's row is fully masked,
since every query sees itself. The math is the same unfused math as before;
K/V memory is `O(S)` per rank, the scores `O(S²/cp)`.

**Loss and gradients.** Each CP rank takes the mean over its own tokens. The
gradient on a weight replica is summed over DP × CP and divided by `dp·cp`:

```
(1 / (dp·cp)) · Σ_dp Σ_cp ∇ mean_local  =  (1 / dp) · Σ_dp ∇ mean_sequence
```

because every CP rank holds the same number of tokens, so the mean of the
local means is the mean over the sequence. Gradients that flow *between* CP
ranks — a query on rank 0 attending to a key on rank 1 — arrive through the
all-gather's backward, before any of this.

In [`train/distributed.py`](train/distributed.py) that is two changes, shared
by all six grad-sync impls:

* `_data_parallel_group()`, the group dense gradients are summed over, is now
  DP × CP. At EP = 1 the experts are reduced with the dense gradients, over
  the same group. The EDP group already spans DP × CP / EP, from phase 1.
* The divisor is `_num_replicas()`, which is `dp·cp`, where it was `dp`. The
  bucket methods' `dp_size` parameter is renamed `num_replicas` to match.

Buckets, overlap and the fused SP sum are untouched. Clipping needed nothing:
CP shards no weight, so the TP × PP model-parallel group still holds exactly
one copy of each gradient. `verify_parameter_consistency` checks dense
weights across DP × CP. `all_reduce_mean` defaults to DP × CP, which makes the
logged loss the mean over every token. The logged token count is multiplied
by `dp·cp`, because `running_tokens` counts this rank's piece. The pipeline
logs from CP rank 0, and its tokens-per-step still counts whole sequences per
DP replica, which is unchanged under CP.

RNG needs nothing either: dropout is 0, and the seeds have no CP offset, as in
Megatron, so CP ranks draw identical initial weights, which the startup check
confirms.

### Checking it

[`tools/check_context_parallel.py`](tools/check_context_parallel.py) builds
two models from the same seed in one CP > 1 world: a reference with
`context_parallel_size = 1`, which runs the whole sequence on every rank, and
the CP model, which runs this rank's zigzag piece. It feeds both the same
batch and checks:

* that the split keeps exactly `zigzag_positions` and that the pieces tile the
  sequence;
* that the CP logits equal the reference's at this rank's positions;
* that the mean of the CP losses equals the reference loss;
* that every gradient equals the reference's, after the training code's own
  `sync_gradients`.

The reference's gradients are **not** sent through the sync: they are
already the answer, and a wrong divisor would scale both sides alike and
cancel.

It runs in fp32 and in bf16, with different criteria:

* **fp32**: the CP model must match the reference outright, to a relative
  max-element error of 2e-5.
* **bf16**: two bf16 computations that round in different places can't be
  held to a fixed tolerance against each other. Some gradients are pure
  rounding noise; `k_proj.bias`'s is exactly zero in exact arithmetic,
  because a shift shared by every key cancels in the softmax. So both bf16
  models are measured against the **fp32** reference, as relative norm errors
  `‖x − exact‖ / ‖exact‖`, and the CP model's error must stay within **2×**
  the reference model's own. This criterion arrived in phase 3, where it
  caught a real precision loss in the first version of ring attention.

`--verbose` prints every tensor's bf16 errors side by side.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_context_parallel \
    --cp-comm-type all_gather \
    --context-parallel-size 2 --tensor-model-parallel-size 2 --sequence-parallel \
    [--grad-sync-impl fused] [--verbose]
```

Results on 4 × H100 with `all_gather`. Every layout passed; the error shown is
the worst relative gradient error in fp32. In bf16, the CP model's error stays
within 1.1–1.2× the reference's:

| Layout | fp32 grad err |
| --- | --- |
| CP 2 (DP 2) | 8.6e-7 |
| CP 4 | 5.9e-7 |
| CP 4, S = 128 | 1.0e-6 |
| CP 2 × TP 2 | 7.7e-7 |
| CP 2 × TP 2 + SP, each of the six grad-sync impls | 7.7e-7 |

Two deliberately broken versions fail the check. Dividing by `dp` instead of
`dp·cp` gives a relative gradient error of exactly 1.0. Using a plain
lower-triangular mask over the gathered keys gives a logits error of about
0.35.

**Training runs.** 150 steps on wikitext, at `--seq-len 256 --num-layers 4
--d-model 256 --num-heads 8 --dropout 0`, in bf16. Loss at step 150:

| Run | Baseline | With CP |
| --- | --- | --- |
| CP = 1 vs the chapter 7 code, 1 GPU | 7.0185 | 7.0185 (bit-identical log) |
| DP 2 vs DP 2 × CP 2 | 7.0018 | 7.0018 |
| TP 2 + SP vs TP 2 + SP × CP 2, overlapped grad sync | 7.1001 | 7.1000 |
| PP 2 vs PP 2 × CP 2, 4 micro-batches | 6.8812 | 6.8812 |
| CP 2 vs CP 4 | 7.0768 | 7.0767 |

The curves agree at every logged step, to about 1e-4. The pipeline's logged
loss is a bf16 value, so it can differ in its last bf16 step.

Compare against a baseline run under `torchrun`. A single-process run is not
distributed, so its `DataLoader` shuffles without a `DistributedSampler`,
which gives a different data order from any torchrun run at DP = 1. At step
150, the 1-GPU run's 7.0185 against CP 2's 7.0768 is that difference, not CP.

---

## Phase 3 — Ring attention (`p2p`)

Megatron's default, and now this chapter's. Instead of gathering every K/V
block, each rank passes its block to the next rank in the CP ring, `cp − 1`
times, and computes attention against whichever block it holds while the
next one is in flight. K/V memory per rank stays `O(S / cp)`, where
`all_gather` holds all `O(S)`.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --context-parallel-size 4 --dropout 0 --seq-len 256    # --cp-comm-type p2p is the default
```

The code is `ring_attention` in
[`model/context_parallel.py`](model/context_parallel.py), which
`MultiHeadAttention._core_attention` calls when `cp_comm_type == "p2p"`. No
mask is passed: the Transformer builds the `(S/cp, S)` mask only for
`all_gather`, because the ring knows the causal pattern from the zigzag
layout.

### Balanced blocks

At ring step `i`, rank `r` holds the K/V block of rank `src = (r − i) mod cp`.
With the zigzag split, whether `src` is `r`, lower or higher decides which
part of that block `r`'s queries may see:

| K/V from | Which queries participate (current rank) | Which k/v it attends to | Mask |
| --- | --- | --- | --- |
| this rank (step 0) | all | all | causal on the local `[early, late]` concatenation — which is exactly right |
| a lower CP rank | all | its **early** chunk only | none |
| a higher CP rank | the **late** chunk only | all | none |

**A worked example: S = 16, CP = 4.** The sequence is cut into `2·cp = 8`
chunks of 2 tokens. Rank `r` keeps chunk `r` (its **early** chunk) and chunk
`7 − r` (its **late** chunk):

| Rank | Early chunk | Late chunk | Positions held |
| --- | --- | --- | --- |
| 0 | c0 | c7 | 0 1, 14 15 |
| 1 | c1 | c6 | 2 3, 12 13 |
| 2 | c2 | c5 | 4 5, 10 11 |
| 3 | c3 | c4 | 6 7, 8 9 |

Take **rank 1**: its queries sit at positions 2, 3, 12, 13. Causality says
query position `p` may see key position `q` only if `q ≤ p`. Here are its
queries against every key, grouped by the rank that owns the key (✓ visible,
· masked):

```
                 rank 0      rank 1      rank 2      rank 3
key pos →      0 1 14 15   2 3 12 13   4 5 10 11   6 7 8 9
query  2       ✓ ✓  ·  ·   ✓ ·  ·  ·   · ·  ·  ·   · · · ·
query  3       ✓ ✓  ·  ·   ✓ ✓  ·  ·   · ·  ·  ·   · · · ·
query 12       ✓ ✓  ·  ·   ✓ ✓  ✓  ·   ✓ ✓  ✓  ✓   ✓ ✓ ✓ ✓
query 13       ✓ ✓  ·  ·   ✓ ✓  ✓  ✓   ✓ ✓  ✓  ✓   ✓ ✓ ✓ ✓
```

Each column group is one row of the table above:

* **Own block (step 0).** Rank 1's keys 2, 3, 12, 13 are in the same order as
  its queries, and that order is increasing, so the ordinary lower-triangular
  mask on the local indices is exactly right. This is the only masked block.
* **A lower rank (rank 0).** Keys 0 and 1, rank 0's early chunk, come before
  every rank 1 query, so all four queries see them. Keys 14 and 15, its late
  chunk, come after every rank 1 query, so none do. The visible part is **all
  queries × rank 0's early chunk**, a full rectangle with no mask.
* **A higher rank (ranks 2 and 3).** Rank 2's keys 4, 5, 10, 11 come after rank
  1's early queries (2 and 3) and before its late queries (12 and 13). The
  visible part is **rank 1's late queries × all of rank 2's keys**, again a full
  rectangle. Rank 3 is the same.

It holds for every pair of ranks. For a lower rank `j < r`, j's early chunk
`c_j` comes before anything r holds, and j's late chunk `c_{2cp−1−j}` comes
after r's late chunk. For a higher rank `j > r`, both of j's chunks lie
strictly between r's two chunks, since `r < j` and `2cp−1−j < 2cp−1−r`.

This matters in two ways. Every off-diagonal step is a dense, unmasked
attention. And every off-diagonal step is exactly **half a block**, either half
the keys or half the queries, on every rank at every step, which is what the
zigzag split is for. A contiguous split would leave rank 0 almost idle and the
last rank doing most of the work.

### Forward: merging blocks

Each block's attention returns its output, normalized within the block, and
its log-sum-exp (LSE). The running result is merged with the online-softmax
rule, in fp32:

```
lse_new = logaddexp(lse, lse_block)
out     = out · exp(lse − lse_new) + out_block · exp(lse_block − lse_new)
```

For a higher-rank block only the late half of `out` and `lse` is updated, in
place through views. The diagonal block initializes both, so no `−inf`
placeholder is ever merged.

### Backward

A custom `autograd.Function`. Each block's gradients are computed from the
**final** `out` and `lse`. `P = exp(scores − lse_final)` is that block's
share of the full softmax, so per-block gradients simply add, as in
flash-attention's backward:

```
dV = Pᵀ dO     dP = dO Vᵀ     dS = P ⊙ (dP − delta) · scale     dQ = dS K     dK = dSᵀ Q
delta = rowsum(dO ⊙ out)
```

The K/V blocks travel the ring again, and **the dK/dV of each block travels
with it**. At step `i`, rank `r` adds its share to the block it holds and
passes the accumulated gradient on. After the last step, rank `r` holds the
block of rank `r + 1`, so one final hop delivers each block's complete
gradient to its owner. That is `cp` gradient hops against `cp − 1` K/V hops.
The gradient is sent in fp32, so the `cp`-way sum is not rounded at every
hop.

### Precision

The first version passed the fp32 check but in bf16 was 2.3–4.4× less
accurate than the unsplit model, where `all_gather` stays within about 1.2×.
The bf16 criterion in the checker, against the fp32 reference, was
introduced to measure exactly this. Two causes, two fixes:

* **Rounded partial results.** A bf16 `torch.matmul` accumulates in fp32
  but rounds its *result* to bf16. The ring adds up `cp` partial results per
  output: block outputs, dQ, and the dK/dV that travel the ring. Rounding
  each one costs `cp` roundings where unsplit attention pays one. The fix is
  `torch.bmm(..., out_dtype=torch.float32)`: the same tensor-core kernel,
  with the fp32 result kept (`_matmul_fp32`).
* **`delta` from a rounded output.** `dP − delta` nearly cancels, so the
  error in `out` is amplified. The forward keeps its fp32 `out` for the
  backward (`B · H · S/cp · D` fp32 per layer, like the LSE) and returns a
  bf16 copy.

After both fixes, `p2p`'s bf16 error is 1.2–1.6× the unsplit model's.
Restoring the per-block rounding is one of the negative controls below, and
it fails the check at 2.4×.

Inside `ring_attention`, autocast is turned off. The inputs are first cast to
the autocast dtype: under bf16 autocast, RoPE leaves `q` and `k` in fp32 and
`v` in bf16, and autocast would have cast them for the matmul anyway.

### Overlap

The `batch_isend_irecv` for step `i + 1` is launched **before** step `i`'s
compute. NCCL runs on its own stream, and `wait()` only makes the compute
stream wait, so the host never blocks. With `CUDA_DEVICE_MAX_CONNECTIONS=1`
there is a single hardware queue, so overlap only happens if the transfer is
launched first. There is no `torch.cuda.synchronize()` anywhere in the ring.
In the backward, the next K/V hop goes out before the step's compute. The
gradient hop can only go out after it, so receiving the previous rank's
gradient overlaps this step's compute instead.

Double buffers are safe without extra synchronization: a receive into the
buffer that the last step's compute read is enqueued on the NCCL stream after
an event on the compute stream, so it can't start before that compute
finishes.

Measured on 4 × H100 (NVLink), CP = 4, B = 1, 16 heads, `d_head` 64, bf16,
forward plus backward of one attention layer. "Compute only" replaces each
hop with a local copy:

| S | `CUDA_DEVICE_MAX_CONNECTIONS` | ring | compute only | exposed comm | `all_gather` (unfused) |
| --- | --- | --- | --- | --- | --- |
| 8k | 1 | 10.88 ms | 10.40 ms | 0.48 ms (4.4%) | 8.89 ms |
| 8k | 8 | 10.62 ms | 10.39 ms | 0.23 ms (2.2%) | 8.89 ms |
| 32k | 1 | 153.0 ms | 151.2 ms | 1.79 ms (1.2%) | — |
| 32k | 8 | 152.1 ms | 151.2 ms | 0.93 ms (0.6%) | — |

An Nsight trace at S = 32k shows 10 NCCL kernels per layer, as designed: 3
K/V hops forward, then 3 K/V and 4 gradient hops backward. With one connection,
77–80% of NCCL kernel time runs concurrently with attention kernels; with 8
connections, 93–94%. What can't overlap is mainly the final gradient hop,
which has no compute left behind it.

The ring's *compute* is slower than the unfused `all_gather` path at 8k
(10.4 vs 8.9 ms). The math block kernel recomputes the scores in the backward
and does the softmax in fp32 elementwise ops. That is what the flash block
kernel of [phase 7](#phase-7--flash-block-kernel-and-long-sequence-benchmarks)
is for; the communication is already hidden.

### Checking it

`tools/check_context_parallel.py` defaults to `--cp-comm-type p2p`. On
4 × H100 every layout passed. fp32 gradients match to about 1e-6 (worst
1.6e-6). bf16 error is 1.2–1.6× the unsplit model's, within the 2× bound.
The layouts:

* CP 2 and CP 4, at S = 64, 128 and 512;
* CP 2 alongside DP 2;
* CP 2 × TP 2;
* CP 2 × TP 2 + SP under each of the six grad-sync impls.

Three deliberately broken rings fail the check:

* treating higher-rank blocks like lower-rank ones gives a logits error of
  0.82;
* halving the returned dK (standing in for a lost gradient hop) gives a
  gradient error of 0.5;
* restoring the per-block bf16 rounding gives 2.4× the reference's bf16
  error.

**Training runs**, with the same settings as phase 2 (150 steps, bf16). Loss
at step 150:

| Baseline | With `p2p` |
| --- | --- |
| CP 2, `all_gather`: 7.0768 | CP 2: 7.0767; CP 4: 7.0767 |
| TP 2 + SP: 7.1001 | CP 2 × TP 2 + SP, overlapped grad sync: 7.1000 |
| DP 2: 7.0018 | CP 2 × DP 2: 7.0018 |
| PP 2, 4 micro-batches: 6.8812 | PP 2 × CP 2: 6.8812 |

The curves agree at every logged step to about 1e-4, apart from the
pipeline's bf16-rounded logged loss. The final consistency check finds every
replica identical in every run.

---

## Phase 4 — MoE under context parallelism

The experts themselves need nothing: they see tokens, wherever those came
from. EP across CP ranks (examples B and C) is the existing all-to-all
dispatcher on the phase 1 groups, and expert gradients are summed over the
expert-data-parallel group and divided by `dp · cp` like every other
gradient. What changes is the router's load-balancing statistics
(`model/moe/router.py`), and the scale their gradient starts from
(`train/trainer.py`). `--moe-compile-routing` is refused under CP. Its fused
graph computes the statistics without a collective.

### The statistics group

The load-balancing loss over `T` tokens is

```
aux = coeff · E / (k · T²) · Σ_e  P_e · f_e
```

Here `P_e` sums the router probabilities of expert `e` over the tokens, and
`f_e` counts the tokens whose top-k includes `e`. Both are sums over the
whole sequence, but a CP rank only routes its `S / cp` tokens of it. So the
counts `f_e` are all-reduced over the ranks that together hold whole
sequences, and `T` becomes the total over those ranks. The probabilities
`P_e` stay local, because they carry the gradient. Each rank's `aux` is then
the **share** of the whole sequence's loss that comes from its own tokens.
The shares of all the ranks add up to the whole-sequence loss.

Which ranks hold whole sequences depends on the dispatcher:

| Routing sees | Statistics group | Size |
| --- | --- | --- |
| whole sequences (CP = 1, no SP-partitioned routing) | none | 1 |
| a TP shard (alltoall dispatcher, TP > 1) | TP | `tp` |
| a CP shard | CP | `cp` |
| a TP shard of a CP shard | TP × CP (Megatron's `tp_cp_group`) | `tp · cp` |

The z-loss is a mean over tokens, so its coefficient is divided by the
group size. That turns each rank's mean over its own tokens into its share
of the mean over the sequence. The value logged as `aux` is the whole
sequence's, rebuilt from the all-reduced probability sums, which ride in the
same all-reduce detached. So a CP run logs the same `aux` as an unsplit
run.

The router reads CP from the config, not from the process groups, as
attention does. A CP = 1 model can then run inside a CP > 1 world. This is
how the checker builds its reference, and an early version that read the
process groups made that reference all-reduce over CP peers holding
identical copies of the batch.

### The aux-loss gradient scale

The main loss and the aux loss reach the DP × CP average differently.
Take CP = 2, where each rank holds half the tokens:

* **Main loss:** each rank computes the mean over its own tokens. The
  average of the two rank means is the mean over the sequence, so dividing
  the summed gradient by `cp` is right.
* **Aux loss:** each rank computes its share, and the two shares *add* to
  the sequence's loss. The gradient wanted is the sum of the shares'
  gradients, but the DP × CP sync divides that sum by `cp = 2`.

So the backward scale the aux losses start from
(`MoEAuxLossAutoScaler`) is multiplied by `cp`. On the single-stage path it
is `cp`, times the GradScaler scale under fp16. On the pipeline path it is
`cp / num_microbatches`. This is Megatron's
`loss_scale * cp_size / num_microbatches`.






---

## Phase 5 — Composition: SP, PP, every grad-sync impl, checkpoints

*Dropped.* This phase was planned as a sweep of CP against every other
feature, and it is not being done. Pipeline parallelism in particular is
out of scope for this chapter from here on. Most of the combinations were
already covered along the way:

* **Sequence parallelism.** It is in the checker layouts of phases 2–4 and
  in their training runs.
* **Every `--grad-sync-impl`.** All six pass the phase 3 checker at
  CP 2 × TP 2 + SP. The phase 4 checker also runs the fused sync with
  EP 4.
* **The final consistency check.** It runs over DP × CP and finds every
  replica identical in every training run above.
* **Pipeline parallelism.** It works for the runs shown: CP splits the
  inter-stage tensors to `(B, S/cp[/tp], D)`. It is not tested further, and
  later phases do not consider it.

Not checked under CP: `--clip-from-buckets`, and saving and loading
checkpoints. CP ranks hold identical weights, so neither is expected to
change, but neither has been run.

---

## Phase 6 — CUDA graphs

`--cuda-graph` now works with CP. It captures forward, loss and backward
once, after the eager warmup steps, and replays them every step (see
[`train/cuda_graph.py`](train/cuda_graph.py)). The CP code met the graph's
rules as it was, so the graph wrapper did not change:

* **Static inputs.** The zigzag split runs in the trainer, before the batch
  is copied into the graph's static input buffers. The graph only ever sees
  `(B, S/cp)` tokens.
* **No rebuilt tables.** The RoPE rows at the zigzag positions, the
  `all_gather` mask and the ring's local causal mask are cached when first
  built, which happens in the warmup steps. The capture reads the cached
  tensors.
* **NCCL connections.** NCCL sets up its point-to-point connections on first
  use, which is illegal mid-capture. The warmup steps make every ring hop,
  in forward and backward, before the capture.
* **Streams.** The ring's sends and receives run on NCCL's stream, and
  `wait()` only makes the capturing stream wait for them. The capture records
  that as a dependency between graph nodes, so the replay keeps the
  overlap.
* **The aux-loss scale.** `cp` included, it is one tensor that the trainer
  updates in place. Graphs need bf16, so it never changes anyway.

What did change is outside CP:

* **The flag check** (`train/train.py`) no longer refuses CP. MoE with the
  allgather dispatcher needs `--moe-compile-routing` to be captured, which
  CP refuses ([phase 4](#phase-4--moe-under-context-parallelism)). So under
  CP, the `--cuda-graph` check points to the alltoall dispatcher with
  drop-and-pad instead.
* **A chapter 7 bug** (`model/mlp.py`). The dense MLP always entered the
  tensor-parallel RNG fork around its dropout. That fork swaps CUDA
  generator states, which a capture forbids, even when `p = 0` and nothing
  is drawn. So dense TP with `--cuda-graph` failed at capture. Chapter 7 had
  only captured MoE models, whose experts replace that MLP. The MLP now
  skips the fork at `p = 0`, as attention already did. Each failing rank
  then hung in `destroy_process_group`, which hid the traceback. That is
  why it showed up as a hang rather than an error.

### Checking it

Training runs, eager vs `--cuda-graph`, with the phase 2 settings (150
steps, bf16) and `--grad-sync-impl bucketed`. The overlapped impls fire
from backward hooks and cannot be captured. Loss at step 150, and
throughput after the capture:

| Layout | Eager | Graph | Eager tok/s | Graph tok/s |
| --- | --- | --- | --- | --- |
| CP 2, `p2p` | 7.0767 | 7.0767 | 119k | 291k |
| CP 4, `p2p` | 7.0767 | 7.0767 | 88k | 292k |
| CP 2, `all_gather` | 7.0768 | 7.0768 | 157k | 313k |
| CP 2 × DP 2 | 7.0018 | 7.0018 | 235k | 571k |
| CP 2 × TP 2 + SP | 7.1000 | 7.1000 | 94k | 284k |
| TP 2 + SP (no CP; the MLP fix) | 7.0318 | 7.0318 | 254k | 489k |
| MoE, CP 2 × EP 2, alltoall drop-and-pad, grouped GEMM | 7.1149 | 7.1149 | 77k | 209k |

The graph replays the same kernels, so the loss matches eager at every
logged step, to all four printed digits. The final consistency check finds
every replica identical. This model is tiny (d = 256 at S = 256), so its
eager steps are bound by kernel-launch overhead. The CP ring adds `cp`
blocks per attention layer, each several small kernels, so the graph's gain
grows with CP: 2.4× at CP 2, 3.3× at CP 4.

**Overlap in the replay.** Nsight trace of two steps after the capture
(CP 4, `p2p`, S = 4096, `CUDA_DEVICE_MAX_CONNECTIONS=8`, graph nodes traced
individually). This is the fraction of the ring's send/receive kernel time
that runs alongside compute:

| | Eager | Graph |
| --- | --- | --- |
| Ring overlap, per device | 42–52% | 83–85% |

The graph overlaps more, not less. Eager launches the small block kernels
one at a time from Python, so a send often finds nothing to run beside
it. The replay has every kernel queued up front.

The graph runs print an autograd warning that the `AccumulateGrad` stream
does not match. It comes from the warmup steps running on a side stream,
as the PyTorch capture recipe prescribes. The matching losses show it is
harmless here.

---

## Phase 7 — Flash block kernel and long-sequence benchmarks

`--attention-backend sdpa` computes attention with PyTorch's fused kernels,
everywhere attention runs. `math`, the matmul–softmax–matmul of the earlier
phases, stays the default, so the earlier results are unchanged.

| Path | `math` | `sdpa` |
| --- | --- | --- |
| CP = 1 | scores with an additive causal mask | `scaled_dot_product_attention(is_causal=True)`, no mask tensor |
| `all_gather` | scores with the `(S/cp, S)` mask | SDPA with the mask in boolean form |
| `p2p`, each ring block | `_attention_block` (plain matmuls) | the fused kernel's own ops, below |

### Fused ring blocks

The ring needs two things from a block kernel. The forward must return
the block's **log-sum-exp**, so that blocks can be merged. The backward
must accept the log-sum-exp and output of the **finished** attention, not
of the block. With those, the probabilities it recomputes are this block's
share of the full softmax, and the gradients it returns are this block's
share of the full gradient ([phase 3](#backward)). SDPA's public function
offers neither, but the aten ops underneath it do:

| Input dtype | Kernel | Forward op | Backward op |
| --- | --- | --- | --- |
| bf16 / fp16, cuDNN SDPA enabled | cuDNN | `_scaled_dot_product_cudnn_attention` | `..._cudnn_attention_backward` |
| bf16 / fp16, cuDNN SDPA disabled | flash attention 2 | `_scaled_dot_product_flash_attention` | `..._flash_attention_backward` |
| fp32 | memory-efficient | `_scaled_dot_product_efficient_attention` | `..._efficient_attention_backward` |

`_fused_kernel` in `model/context_parallel.py` picks the kernel that SDPA
itself picks at CP = 1, so the comparison is fair. A few details of the
ops:

* **Log-sum-exp layouts.** cuDNN returns its log-sum-exp as `(B, H, S, 1)`.
  The efficient kernel pads it to a multiple of 32 along `S`, and its
  backward wants the padded shape back.
* **Bookkeeping arguments.** The backward ops take sequence offsets and
  dropout RNG state. Without variable-length batches or dropout, `None`
  works for all of them, so no forward has to be rerun to produce them.
* **Causal masking.** It is top-left aligned on the square diagonal block,
  the only block that uses it.
* **Precision.** Each block's output and gradients come back in bf16, and
  the merge and the accumulators stay fp32 as before. The backward ops
  compute `delta = rowsum(dO · O)` from the output they are given, which
  must be in the input dtype. So the fused path loses the fp32 `O` that the
  math path keeps ([phase 3](#precision)).

**Why cuDNN rather than flash.** The plan named flash, but on an H100
cuDNN's attention is about 1.5× faster at every block shape (forward and
backward, 16 heads of 64, bf16):

| Shape | flash | cuDNN |
| --- | --- | --- |
| full causal, S = 128k (the CP = 1 call) | 422 ms | 284 ms |
| CP 2 diagonal, 64k causal | 106 ms | 71 ms |
| CP 2 half block, 32k × 64k | 103 ms | 68 ms |

SDPA already dispatches CP = 1 to cuDNN. A first version used flash in the
ring, so it was racing a 1.5× faster kernel and scaled poorly: CP 2 was
only 1.36× faster than CP 1 at 128k. Replacing the ring's hops with local
copies left the time unchanged, so communication was not the cause. The
block timings above, summed, accounted for the whole step.

### Checking it

`tools/check_context_parallel.py --attention-backend sdpa` runs both
models on the fused kernels. Its fp32 pass therefore checks the efficient
kernel, and its bf16 pass checks cuDNN. Every layout passed:

* CP 4;
* CP 2 at S = 512;
* CP 4 `all_gather`;
* CP 2 × TP 2 + SP;
* MoE CP 2 × DP 2 × EP 4;
* CP 4 with cuDNN attention disabled, which checks the flash fallback.

fp32 errors are about 1e-6, and bf16 errors are 1.1–1.7× the reference's.
Dropping the causal mask from the diagonal block's backward gives a
gradient error of 12.6.

Training with the phase 2 settings, loss at step 150. The `math` CP 2 run
reached 7.0767:

| Run | Loss |
| --- | --- |
| `sdpa` CP 2, `p2p` | 7.0767 |
| `sdpa` CP 4, `p2p` | 7.0766 |
| `sdpa` CP 4, `all_gather` | 7.0765 |
| `sdpa` CP 4, `p2p`, `--cuda-graph` | 7.0768 |

### Long sequences

These are whole training steps: forward, loss and backward in bf16. The
model has 4 layers, d = 1024, 16 heads of 64, and vocabulary 4096. Each
step is one sequence, split over the CP ranks (one H100 each, NVLink).
The table shows step time in ms, with peak memory per GPU in GiB:

| S | `math` CP 1 | `sdpa` CP 1 | `sdpa` `p2p` CP 2 | `sdpa` `p2p` CP 4 | `sdpa` `all_gather` CP 4 | `math` `p2p` CP 4 | `math` `all_gather` CP 4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8k | 147 (35.5) | 17.5 (2.1) | 12.6 (1.2) | 14.3 (0.8) | 12.5 (1.0) | 47 (2.0) | 41 (9.3) |
| 16k | OOM | 40 (3.8) | 27 (2.1) | 19 (1.2) | 31 (1.9) | 165 (6.1) | 145 (35.4) |
| 32k | OOM | 114 (7.3) | 65 (3.8) | 42 (2.1) | 95 (4.7) | 622 (21.9) | OOM |
| 64k | OOM | 363 (14.2) | 200 (7.3) | 110 (3.8) | 333 (13.6) | OOM | OOM |
| 128k | OOM | 1289 (28.2) | 678 (14.3) | 356 (7.3) | 1280 (44.8) | OOM | OOM |

What the table shows:

* **The fused kernels come first.** At 8k they are 8.4× faster than
  `math` and use a seventeenth of the memory. `math` materializes every
  `S × S` score matrix, so it runs out of memory at 16k on one GPU. Even
  with CP 4 it only reaches 32k.
* **`p2p` scales almost linearly at long sequences.** Against CP 1 at 128k
  it is 1.90× faster on 2 GPUs and 3.62× on 4. Its memory halves with each
  doubling of CP, because every rank holds `S/cp` tokens and one K/V block
  in flight.
* **At short sequences, CP is not worth it.** At 8k, CP 4 is no faster than
  CP 2. Each block is too small to fill the GPU, and the fixed per-step
  costs remain.
* **`all_gather` with SDPA hardly gains.** Its mask is arbitrary as far as
  the kernels can tell, so SDPA uses the masked memory-efficient kernel.
  That kernel computes the masked-out half of the scores as well. The mask
  itself is an `(S/cp) × S` tensor, and the gathered K/V is the full
  sequence's. At 128k it is no faster than one GPU and uses more memory
  (44.8 GiB). `all_gather` remains the reference, and `p2p` is the path to
  use.

The ring's communication stays hidden. With the hops replaced by local
copies, CP 4 at 128k takes 487 ms against 494 ms with them, measured on
the earlier flash blocks. The [phase 6](#phase-6--cuda-graphs) Nsight
traces show the same overlap inside a CUDA graph.

---

## Phase 8 — Documentation

*Planned.* A `Megatron-CP-Implementation.md` in the style of
[`Megatron-MOE-Implementation.md`](Megatron-MOE-Implementation.md), walking
through Megatron's and Transformer Engine's CP path in detail, and the final
form of this README with findings and how to run.

---

## Background: chapter 7

This chapter starts from chapter 7 (expert parallelism), whose code it
inherits unchanged except where CP needs it. The chapter 7 walk-through —
process groups for EP, the all-to-all token dispatcher, expert gradient sync,
the global gradient norm, drop-and-pad and CUDA graphs — lives in that
chapter's README. Still in this repository:

* [Megatron — MoE implementation](Megatron-MOE-Implementation.md)
* [Optimization 1 — segment broadcast](optimization1-SegmentBroadcast.md)
* [Optimization 2 — Triton segment-broadcast kernel](optimization2-TritonKernelSegmentBroadcast.md)
* [Optimization 3 — gradient sync](optimization3-GradientSync.md)
* [Optimization 4 — compiled routing](optimization4-CompiledRouting.md)
* [Optimization 5 — CUDA graphs](optimization5-CudaGraphs.md)
* [CLI guide](cli-guide.md)
