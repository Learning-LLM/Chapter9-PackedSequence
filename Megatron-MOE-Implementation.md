# Megatron — MoE implementation

How Megatron-LM (`megatron/core`) runs a mixture-of-experts layer with expert
parallelism, traced end to end on one concrete configuration: which rank holds
which weights, which data it reads, and every row that moves in the forward
pass, the backward pass and the gradient sync.

All code references are to the Megatron-LM checkout this chapter was written
against (`megatron/core/...`). The per-expert token counts used throughout are
invented for illustration, but they are internally consistent: every table
adds up, and every number in a later step is derived from earlier ones.

## Contents

- [1. The running example](#1-the-running-example)
- [2. The layout: who holds what](#2-the-layout-who-holds-what)
- [3. How the input data is fed](#3-how-the-input-data-is-fed)
- [4. The pieces of the MoE layer](#4-the-pieces-of-the-moe-layer)
- [5. Forward pass, step by step (all-to-all dispatcher)](#5-forward-pass-step-by-step-all-to-all-dispatcher)
- [6. Backward pass, step by step](#6-backward-pass-step-by-step)
- [7. Gradient sync after backward](#7-gradient-sync-after-backward)
- [8. Gradient norm, clipping and the optimizer step](#8-gradient-norm-clipping-and-the-optimizer-step)
- [9. RNG streams](#9-rng-streams)
- [10. The other dispatcher: all-gather](#10-the-other-dispatcher-all-gather)
- [11. Static shapes: drop-and-pad and CUDA graphs](#11-static-shapes-drop-and-pad-and-cuda-graphs)
- [12. Every collective in one table](#12-every-collective-in-one-table)
- [13. Code map](#13-code-map)

---

## 1. The running example

| Setting | Value |
|---|---|
| GPUs (world size) | 8 |
| Tensor parallel (TP) | 2 |
| Expert parallel (EP) | 2 |
| Pipeline parallel (PP) | 1 |
| Expert tensor parallel (ETP) | 2 (Megatron's default: ETP = TP) |
| Sequence parallelism (SP) | on |
| Dense data parallel (DP) | 8 / (TP · PP) = **4** |
| Expert data parallel (EDP) | 8 / (ETP · EP · PP) = **2** |
| Experts | 8 (E0–E7), top-2 routing |
| Micro-batch size B | 4 |
| Sequence length S | 100 |
| Hidden size H | 512 |
| Expert FFN hidden size | 1024 |
| Dispatcher | `alltoall` (Section 10 covers `allgather`) |
| Dtype | bf16 activations, fp32 router |

Two words are used carefully below:

* **token** — one position of one sample: a vector of `H = 512` numbers.
* **row** — one *(token, chosen expert)* pair. With top-2 every token becomes
  two rows, so a rank with 200 tokens builds 400 rows. All dispatcher counts
  are in rows.

---

## 2. The layout: who holds what

### Two numberings over the same GPUs

Megatron builds **two** rank generators over the same 8 GPUs
(`parallel_state.py`, `initialize_model_parallel`, ~950–990):

* **Dense layers** (embedding, attention, LayerNorm, router), order `tp-cp-dp-pp`:

  ```
  rank = dp · TP + tp            = dp · 2 + tp
  ```

* **Expert layers**, order `tp-ep-dp-pp` with the expert sizes (ETP, EP, EDP):

  ```
  rank = edp · (ETP · EP) + ep · ETP + tp      = edp · 4 + ep · 2 + tp
  ```

Both must give the same pipeline groups (asserted). Comparing the two formulas
gives the key identity:

```
dp = edp · EP + ep
```

**Expert parallelism is carved out of data parallelism.** Two ranks that are
data-parallel replicas for attention can hold *different* experts.

### The per-rank table

| Rank | tp | dp | ep | edp | Attention weights | Experts held | Expert FFN half | Micro-batch it loads | Sequence positions after SP split | Activation entering MoE | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | TP shard 0 | E0–E3 | half 0 (FFN cols 0–511) | samples 0–3 | 0–49 | `[50, 4, 512]` | 200 |
| 1 | 1 | 0 | 0 | 0 | TP shard 1 | E0–E3 | half 1 (FFN cols 512–1023) | samples 0–3 | 50–99 | `[50, 4, 512]` | 200 |
| 2 | 0 | 1 | 1 | 0 | TP shard 0 | E4–E7 | half 0 | samples 4–7 | 0–49 | `[50, 4, 512]` | 200 |
| 3 | 1 | 1 | 1 | 0 | TP shard 1 | E4–E7 | half 1 | samples 4–7 | 50–99 | `[50, 4, 512]` | 200 |
| 4 | 0 | 2 | 0 | 1 | TP shard 0 | E0–E3 | half 0 | samples 8–11 | 0–49 | `[50, 4, 512]` | 200 |
| 5 | 1 | 2 | 0 | 1 | TP shard 1 | E0–E3 | half 1 | samples 8–11 | 50–99 | `[50, 4, 512]` | 200 |
| 6 | 0 | 3 | 1 | 1 | TP shard 0 | E4–E7 | half 0 | samples 12–15 | 0–49 | `[50, 4, 512]` | 200 |
| 7 | 1 | 3 | 1 | 1 | TP shard 1 | E4–E7 | half 1 | samples 12–15 | 50–99 | `[50, 4, 512]` | 200 |

Megatron keeps activations **sequence-first**, `[S, B, H]`, so a rank's
sequence shard is `[S/TP, B, H] = [50, 4, 512]`.

### The process groups

| Group | How it is formed | Groups | Used for |
|---|---|---|---|
| TP (= ETP) | same `dp`, varying `tp` | `{0,1} {2,3} {4,5} {6,7}` | attention collectives; the expert all-gather / reduce-scatter |
| DP (dense) | same `tp`, varying `dp` | `{0,2,4,6} {1,3,5,7}` | averaging dense gradients |
| EP | same `tp`, `edp`; varying `ep` | `{0,2} {1,3} {4,6} {5,7}` | **the token all-to-all** |
| EDP | same `tp`, `ep`; varying `edp` | `{0,4} {1,5} {2,6} {3,7}` | averaging expert gradients |
| TP×EP | same `edp` | `{0,1,2,3} {4,5,6,7}` | exchanging per-expert counts |
| MP (TP×PP) | dense model-parallel | `{0,1} {2,3} {4,5} {6,7}` | dense part of the grad norm |
| TP×EP×PP | expert model-parallel | `{0,1,2,3} {4,5,6,7}` | expert part of the grad norm |

The all-to-all partner of rank 0 is **rank 2, not rank 1**. The all-to-all
only connects ranks with the same `tp` index: rank 1 trades with rank 3.

### The picture

```
                island A (edp = 0)                          island B (edp = 1)
        samples 0–7, one full copy of E0–E7          samples 8–15, an identical copy
       ┌─────────────────────────────────────┐      ┌─────────────────────────────────────┐
       │   ep = 0: E0–E3      ep = 1: E4–E7  │      │   ep = 0: E0–E3      ep = 1: E4–E7  │
tp = 0 │    rank 0  ◄── EP ──►  rank 2       │      │    rank 4  ◄── EP ──►  rank 6       │
       │      ▲ TP                ▲ TP       │      │      ▲ TP                ▲ TP       │
tp = 1 │    rank 1  ◄── EP ──►  rank 3       │      │    rank 5  ◄── EP ──►  rank 7       │
       └─────────────────────────────────────┘      └─────────────────────────────────────┘
                         ▲                                            ▲
                         └──── EDP: 0↔4, 1↔5, 2↔6, 3↔7 (gradient sync only) ────┘
```

* An **island** (a TP×EP group) holds exactly one complete copy of all 8
  experts, split two ways by expert (EP) and two ways by FFN width (TP).
* The two islands never exchange anything during the forward or backward
  pass. They meet only in the gradient sync.
* Attention exists four times: each TP pair is one full copy (dense DP = 4).

### What one expert looks like on one rank

A full expert is `fc1: [1024, 512]` (H → FFN) and `fc2: [512, 1024]` (FFN → H).
The TP pair splits the FFN dimension:

| Weight | Full | Rank 0 (half 0) | Rank 1 (half 1) |
|---|---|---|---|
| fc1 (column-parallel) | `[1024, 512]` | rows 0–511 → `[512, 512]` | rows 512–1023 → `[512, 512]` |
| fc2 (row-parallel) | `[512, 1024]` | cols 0–511 → `[512, 512]` | cols 512–1023 → `[512, 512]` |

Stacked over its 4 local experts (`GroupedMLP` / `TEGroupedMLP`), rank 0 holds
`fc1: [4, 512, 512]` and `fc2: [4, 512, 512]`. Ranks 4 and 5 hold the very same
two halves of the very same experts: they are copies, not further splits.

---

## 3. How the input data is fed

1. **The data loader shards by dense DP.** Each DP index reads its own
   micro-batch `[B=4, S=100]` of token ids; the global batch is
   `4 DP × 4 = 16` samples. Both ranks of a TP pair read the **same**
   micro-batch, and EP ranks — being DP ranks — read **different** ones.

   | dp | Ranks | Samples |
   |---|---|---|
   | 0 | 0, 1 | 0–3 |
   | 1 | 2, 3 | 4–7 |
   | 2 | 4, 5 | 8–11 |
   | 3 | 6, 7 | 12–15 |

2. **Embedding, then the sequence-parallel split.** The TP pair embeds the
   full `[100, 4, 512]` (sequence-first) and scatters it along S: rank 0 keeps
   positions 0–49, rank 1 keeps 50–99, each `[50, 4, 512]`.
3. **Attention** is ordinary TP+SP: all-gather along S inside the pair to
   `[100, 4, 512]`, column-parallel QKV over this rank's heads, row-parallel
   output projection, reduce-scatter back to `[50, 4, 512]`. Attention needs
   whole sequences; that is the only reason S is gathered here.
4. **The MoE layer flattens.** The router and experts treat every token
   independently, so the MoE layer reshapes `[50, 4, 512] → [200, 512]`
   (row index `s · 4 + b`). From here on, position and sample do not matter.

So the MoE layer starts with **200 distinct tokens on each of the 8 ranks**,
1600 in total, 800 per island.

---

## 4. The pieces of the MoE layer

| Piece | File / class | Lives on | Notes |
|---|---|---|---|
| Router | `router.py`, `TopKRouter` | every rank, replicated | Weight `[8, 512]`, fp32. Runs on **this rank's 200 tokens only**. Tagged `sequence_parallel=True` (line ~121) because each TP rank sees different tokens. |
| Dispatcher | `token_dispatcher.py`, `MoEAlltoAllTokenDispatcher` | every rank | Owns all the communication around the experts. |
| Experts | `experts.py`, `TEGroupedMLP` / `GroupedMLP` | `E/EP = 4` per rank | TE linears built with `explicit_expert_comm = is_expert and (tp > 1 or ep > 1)`, which turns off the linears' own TP communication: the dispatcher does it instead. Expert params carry `allreduce = False`. |

`MoELayer.forward` (`moe_layer.py`, ~703) runs
`route → preprocess → dispatch → routed_experts_compute → combine → postprocess`,
which map onto the dispatcher's seven stages:

| Stage | Dispatcher method | Communication |
|---|---|---|
| 1 | `preprocess` (inside `dispatch_preprocess`) | all-gather of counts over TP×EP |
| 2 | `dispatch_preprocess`: permutation 1 | — |
| 3 | `token_dispatch` | **all-to-all over EP** (tokens, probs) |
| 4 | `dispatch_postprocess` | all-gather-v over TP, then permutation 2 |
| — | experts | — |
| 5 | `combine_preprocess` | un-permutation 2, then reduce-scatter-v over TP |
| 6 | `token_combine` | **all-to-all over EP** (reverse) |
| 7 | `combine_postprocess` | un-permutation 1 |

---

## 5. Forward pass, step by step (all-to-all dispatcher)

The walk-through follows island A (ranks 0–3). Island B does exactly the same
thing at the same time on samples 8–15.

### Step F1 — Route (local, plus one tiny all-reduce for the aux loss)

Each rank runs its router on its own `[200, 512]` tokens:

| Tensor | Shape | Meaning |
|---|---|---|
| `logits` | `[200, 8]` fp32 | `tokens @ W_routerᵀ` |
| `probs` | `[200, 8]` | combine weight of each selected expert, 0 elsewhere |
| `routing_map` | `[200, 8]` bool | which 2 experts each token picked |

Counting `routing_map` per column gives each rank's **rows per expert** — the
table the rest of the forward pass is built on:

| Rank (tp, ep) | E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 | Rows for E0–E3 | Rows for E4–E7 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0, 0) | 70 | 40 | 60 | 50 | 45 | 55 | 40 | 40 | 220 | 180 | 400 |
| 1 (1, 0) | 50 | 50 | 50 | 40 | 60 | 50 | 50 | 50 | 190 | 210 | 400 |
| 2 (0, 1) | 40 | 60 | 50 | 50 | 50 | 50 | 50 | 50 | 200 | 200 | 400 |
| 3 (1, 1) | 55 | 45 | 50 | 60 | 40 | 50 | 50 | 50 | 210 | 190 | 400 |

**Load-balancing (aux) loss.** `_apply_aux_loss` →
`get_tokens_per_expert_and_token_count` all-reduces the local per-expert counts
over the **TP** group (the `tp_cp` group; no CP here), so the loss sees whole
sequences rather than one SP half:

| TP pair | E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 | `total_num_tokens` |
|---|---|---|---|---|---|---|---|---|---|
| ranks 0+1 | 120 | 90 | 110 | 90 | 105 | 105 | 90 | 90 | 200 · 2 = 400 |
| ranks 2+3 | 95 | 105 | 100 | 110 | 90 | 100 | 100 | 100 | 400 |

Each rank then computes

```
aux_loss = coeff · E / (topk · N²) · Σ_i  P_i(local) · f_i(global)
```

with `N = 400`, `f_i` the TP-summed counts and `P_i` the sum of **its own** 200
tokens' router scores for expert `i`. The two TP ranks' losses add up to the
loss over the whole sequence, and once the router-weight gradient is summed
over TP (Section 7) the gradient is exact. The z-loss does the same trick by
dividing its coefficient by the TP size. The aux loss is per micro-batch, per
DP rank: it is not reduced across EP or DP. Its gradient is injected in the
backward pass by `MoEAuxLossAutoScaler` attached to `probs`.

### Step F2 — Exchange counts and compute the split sizes (`preprocess`)

Each rank all-gathers its 8-entry count row over its **TP×EP group** (island A:
ranks 0–3), so all four ranks now hold the whole table above, shaped
`[tp, ep, E]`. (The gather returns ranks in group order 0,1,2,3 =
(tp0,ep0),(tp1,ep0),(tp0,ep1),(tp1,ep1); `preprocess` reshapes it to
`[ep, tp, E]` and transposes to `[tp, ep, E]`.)

From that one table every rank computes its own numbers
(`token_dispatcher.py`, ~571–605):

| | Rank 0 (E0–E3) | Rank 1 (E0–E3) | Rank 2 (E4–E7) | Rank 3 (E4–E7) |
|---|---|---|---|---|
| `input_splits` — rows I send to [ep0 rank, ep1 rank] (my row, summed per side) | [220 → self, 180 → rank 2] | [190 → self, 210 → rank 3] | [200 → rank 0, 200 → self] | [210 → rank 1, 190 → self] |
| `output_splits` — rows I receive from [ep0 rank, ep1 rank] (my experts' columns, rows of my TP index) | [220 ← self, 200 ← rank 2] | [190 ← self, 210 ← rank 3] | [180 ← rank 0, 200 ← self] | [210 ← rank 1, 190 ← self] |
| Rows I hold after the all-to-all | 420 | 400 | 380 | 400 |
| `output_splits_tp` — rows held by [tp0, tp1] of my pair | [420, 400] | [420, 400] | [380, 400] | [380, 400] |
| `num_global_tokens_per_local_expert` `[tp, ep, 4]` | see Step F5 | same as rank 0 | see Step F5 | same as rank 2 |
| `tokens_per_expert` (my local experts, all sources) | [215, 195, 210, 200] = 820 | [215, 195, 210, 200] | [195, 205, 190, 190] = 780 | [195, 205, 190, 190] |

Checks worth making once:

* `input_splits[my_ep] == output_splits[my_ep]` — the rows I send to myself.
* Every send matches a receive: rank 0 sends rank 2 **180** rows
  (`input_splits[1]`), rank 2 expects **180** from rank 0 (`output_splits[0]`).
  Rank 2 could only know that number from the exchanged table.
* `output_splits_tp` is identical on both members of a TP pair: they are about
  to all-gather to each other and must agree on the sizes.
* `tokens_per_expert` is identical on both members of a TP pair: after the
  all-gather they run the same experts on the same rows.

**The host sync.** `all_to_all_single` and the uneven all-gather take Python
lists, so these split tensors are copied GPU → CPU. Megatron launches the copies
on a side stream (`cuda_dtoh_stream`) at `cuda_dtoh_point` (default
`"before_permutation_1"`) and blocks at `cuda_sync_point`, which for this
configuration resolves to `"before_ep_alltoall"` (`_maybe_dtoh_and_synchronize`,
~935–974). Permutation 1 therefore overlaps the copy, but the CPU still waits
for the router before it can launch the all-to-all — once per MoE layer.

### Step F3 — Permutation 1 (local)

`permute(hidden_states, routing_map, probs, num_out_tokens=400)` copies every
token once per chosen expert and sorts the 400 rows **by global expert id**,
keeping token order within each expert. Rank 0's buffer:

| Rows | 0–69 | 70–109 | 110–169 | 170–219 | 220–264 | 265–319 | 320–359 | 360–399 |
|---|---|---|---|---|---|---|---|---|
| Expert | E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 |
| Count | 70 | 40 | 60 | 50 | 45 | 55 | 40 | 40 |
| Destination | rank 0 | rank 0 | rank 0 | rank 0 | rank 2 | rank 2 | rank 2 | rank 2 |

Because experts are numbered contiguously per EP rank, sorting by expert also
sorts by destination: the first 220 rows stay, the last 180 go to rank 2.

| Output | Shape (rank 0) |
|---|---|
| `permutated_local_input_tokens` | `[400, 512]` |
| `permuted_probs` | `[400]` |
| `reversed_local_input_permutation_mapping` (saved for Step F9) | `[400]` (source token of each row) |

### Step F4 — All-to-all over EP (`token_dispatch`)

Two all-to-alls over each EP group, one for the token rows and one for their
probabilities, with `output_split_sizes = output_splits` and
`input_split_sizes = input_splits`. Pairs: **0↔2** and **1↔3** (and 4↔6, 5↔7 in
island B).

| Rank | Sends to self | Sends to partner | Receives from self | Receives from partner | Holds after |
|---|---|---|---|---|---|
| 0 | 220 | 180 → rank 2 | 220 | 200 ← rank 2 | 420 rows (E0–E3) |
| 1 | 190 | 210 → rank 3 | 190 | 210 ← rank 3 | 400 rows (E0–E3) |
| 2 | 200 | 200 → rank 0 | 200 | 180 ← rank 0 | 380 rows (E4–E7) |
| 3 | 190 | 210 → rank 1 | 190 | 210 ← rank 1 | 400 rows (E4–E7) |

The receive buffer is ordered by source, each source block sorted by expert:

| Rank | Layout after the all-to-all |
|---|---|
| 0 | `[from rank 0: E0 70, E1 40, E2 60, E3 50 │ from rank 2: E0 40, E1 60, E2 50, E3 50]` |
| 1 | `[from rank 1: E0 50, E1 50, E2 50, E3 40 │ from rank 3: E0 55, E1 45, E2 50, E3 60]` |
| 2 | `[from rank 0: E4 45, E5 55, E6 40, E7 40 │ from rank 2: E4 50, E5 50, E6 50, E7 50]` |
| 3 | `[from rank 1: E4 60, E5 50, E6 50, E7 50 │ from rank 3: E4 40, E5 50, E6 50, E7 50]` |

Rank 0 now holds the E0–E3 rows of the **first halves** (positions 0–49) of
samples 0–7; rank 1 holds the E0–E3 rows of the **second halves**.

### Step F5 — All-gather-v over TP, then permutation 2 (`dispatch_postprocess`)

**All-gather.** Both ranks of a pair hold half of every local expert's FFN, so
both need every row. `gather_from_sequence_parallel_region(...,
group=tp_group, output_split_sizes=output_splits_tp)` concatenates the pair's
buffers (and their probs):

| Pair | Sizes | Result on both ranks |
|---|---|---|
| ranks 0, 1 | [420, 400] | 820 identical rows: every row in island A routed to E0–E3 |
| ranks 2, 3 | [380, 400] | 780 identical rows: every row in island A routed to E4–E7 |

The 820 rows on ranks 0 and 1 are now 16 chunks, ordered
(source tp, source ep, local expert). This is
`num_global_tokens_per_local_expert` flattened:

| Chunk | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Source rank | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 3 | 3 | 3 | 3 |
| Expert | E0 | E1 | E2 | E3 | E0 | E1 | E2 | E3 | E0 | E1 | E2 | E3 | E0 | E1 | E2 | E3 |
| Rows | 70 | 40 | 60 | 50 | 40 | 60 | 50 | 50 | 50 | 50 | 50 | 40 | 55 | 45 | 50 | 60 |

**Permutation 2.** Grouped GEMM wants each expert's rows contiguous.
`sort_chunks_by_idxs` reorders the chunks with the fixed index
`sort_input_by_local_experts = arange(16).reshape(4, 4).T.ravel()
= [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]`:

| Expert | Chunks gathered | Rows | Row range in the sorted buffer |
|---|---|---|---|
| E0 | 70 (r0) + 40 (r2) + 50 (r1) + 55 (r3) | 215 | 0–214 |
| E1 | 40 + 60 + 50 + 45 | 195 | 215–409 |
| E2 | 60 + 50 + 50 + 50 | 210 | 410–619 |
| E3 | 50 + 50 + 40 + 60 | 200 | 620–819 |

The chunk *order* is fixed at construction; only the chunk *sizes* depend on
routing (without the fused TE kernel they are another host-side value, which is
why `"before_permutation_2"` is a possible sync point). On ranks 2 and 3 the same
step gives E4 195, E5 205, E6 190, E7 190 (780 rows).

`dispatch_postprocess` returns `(tokens [820, 512], tokens_per_expert
[215, 195, 210, 200], probs [820])` on ranks 0 and 1.

### Step F6 — Expert compute (local, no communication)

`TEGroupedMLP.forward` on rank 0, per local expert `e` with `n_e` rows:

| Op | Rank 0 | Rank 1 |
|---|---|---|
| input | `[820, 512]` (identical on both) | `[820, 512]` |
| grouped fc1 (half of FFN) | `[820, 512] × [4: 512→512] → [820, 512]` | same shapes, other FFN half |
| activation | `[820, 512]` | `[820, 512]` |
| `× permuted_probs` (inside `bias_act_func`, ~1119) | `[820, 512]` | `[820, 512]` |
| grouped fc2 (row-parallel half) | `[820, 512] × [4: 512→512] → [820, 512]` | `[820, 512]` |
| result | **partial sum** `Y₀` | **partial sum** `Y₁` |

The true expert output is `Y₀ + Y₁`. The experts do no communication
themselves (`explicit_expert_comm`). Multiplying by the probability *before*
fc2 is why Megatron does not allow an fc2 bias on these paths: the bias would
not be scaled. Ranks 2 and 3 do the same for E4–E7 on 780 rows.

### Step F7 — Un-permutation 2 and reduce-scatter-v over TP (`combine_preprocess`)

**Un-permutation 2.** `sort_chunks_by_idxs` with
`restore_output_by_local_experts` puts the 820 rows back in the source order of
Step F5 (`[rank 0's 420 │ rank 1's 400]`).

**Reduce-scatter.** `reduce_scatter_to_sequence_parallel_region(...,
group=tp_group, input_split_sizes=output_splits_tp)` does two jobs in one
collective:

1. **adds** the two partial sums, completing the row-parallel fc2;
2. **returns** to each rank only the rows it received in Step F4.

| Rank | Contributes | Gets back |
|---|---|---|
| 0 | its 820-row partial `Y₀` | 420 rows of `Y₀ + Y₁` (the rows from ranks 0 and 2) |
| 1 | its 820-row partial `Y₁` | 400 rows of `Y₀ + Y₁` (the rows from ranks 1 and 3) |
| 2 | 780-row partial | 380 rows |
| 3 | 780-row partial | 400 rows |

### Step F8 — All-to-all back over EP (`token_combine`)

The Step F4 all-to-all with the split sizes swapped
(`all_to_all(ep_group, hidden, input_splits, output_splits)`):

| Rank | Sends to self | Sends to partner | Receives from partner | Holds after |
|---|---|---|---|---|
| 0 | 220 | 200 → rank 2 (rank 2's tokens, done by E0–E3) | 180 ← rank 2 (rank 0's tokens, done by E4–E7) | 400 |
| 1 | 190 | 210 → rank 3 | 210 ← rank 3 | 400 |
| 2 | 200 | 180 → rank 0 | 200 ← rank 0 | 400 |
| 3 | 190 | 210 → rank 1 | 210 ← rank 1 | 400 |

Every rank is back to its own 400 rows, in exactly the Step F3 order, now
holding expert outputs (already weighted by the router probabilities).

### Step F9 — Un-permutation 1 (`combine_postprocess`)

`unpermute(rows, reversed_local_input_permutation_mapping, restore_shape=[200, 512],
routing_map)` scatter-adds each row into its token: a token that chose E1 and
E5 gets `p₁·E1(x) + p₅·E5(x)`. No probabilities are passed here — they were
applied in Step F6. The result is reshaped to `[50, 4, 512]`, the shape that
came in, and added to the residual stream. (A shared expert, if configured, is
added here too.)

### Forward summary for rank 0

| Step | Op | Group | Rank 0 sends | Rank 0 receives | Shape after |
|---|---|---|---|---|---|
| F1 | aux-loss count all-reduce | TP {0,1} | 8 ints | 8 ints | — |
| F2 | count all-gather | TP×EP {0,1,2,3} | 8 ints | 24 ints | — |
| F2 | GPU → CPU copy of splits | — | — | — | **host sync** |
| F3 | permutation 1 | local | — | — | `[400, 512]` |
| F4 | all-to-all (tokens + probs) | EP {0,2} | 180 rows | 200 rows | `[420, 512]` |
| F5 | all-gather-v (tokens + probs) | TP {0,1} | 420 rows | 400 rows | `[820, 512]` |
| F5 | permutation 2 | local | — | — | `[820, 512]` |
| F6 | grouped fc1 → act → ×p → fc2 | local | — | — | `[820, 512]` partial |
| F7 | un-permutation 2 | local | — | — | `[820, 512]` |
| F7 | reduce-scatter-v | TP {0,1} | 400 rows | 420 rows | `[420, 512]` |
| F8 | all-to-all (reverse) | EP {0,2} | 200 rows | 180 rows | `[400, 512]` |
| F9 | un-permutation 1 | local | — | — | `[200, 512]` → `[50, 4, 512]` |

One row of activations is `512 × 2 B = 1 KiB` in bf16.

---

## 6. Backward pass, step by step

No collective in the backward pass is hand-written. Every communication op is an
autograd function whose backward is its transpose:

| Forward op | Its backward |
|---|---|
| all-to-all with splits (out = A, in = B) | all-to-all with splits (out = B, in = A) (`_AllToAll.backward`, `mappings.py` ~473) |
| all-gather-v over TP | reduce-scatter-v over TP |
| reduce-scatter-v over TP | all-gather-v over TP |
| permute (gather rows) | scatter-add rows |
| unpermute (scatter-add rows) | gather rows |
| sort chunks | un-sort chunks |

So gradients flow back along exactly the path the activations took. For rank 0,
starting from `dY` (the gradient of the MoE output, `[50, 4, 512]`):

| Step | Op (backward of …) | Group | Rank 0 sends | Rank 0 receives | Result on rank 0 |
|---|---|---|---|---|---|
| B1 | un-permutation 1 → gather | local | — | — | `[400, 512]`: each token's gradient copied to its 2 rows |
| B2 | all-to-all back → all-to-all | EP {0,2} | 180 rows → rank 2 | 200 rows ← rank 2 | `[420, 512]` |
| B3 | reduce-scatter-v → all-gather-v | TP {0,1} | 420 rows | 400 rows | `[820, 512]`, identical on ranks 0, 1 |
| B4 | un-permutation 2 → sort chunks | local | — | — | `[820, 512]`, expert-major |
| B5 | fc2 | local | — | — | `dW2` for half 0 of E0–E3; `d(act·p)` `[820, 512]` |
| B6 | `× p` | local | — | — | `d act` `[820, 512]`; `dp` `[820]` **partial** (sums over this FFN half only) |
| B7 | activation, fc1 | local | — | — | `dW1` for half 0; `dX` `[820, 512]` **partial** (fc1 is column-parallel) |
| B8 | permutation 2 → un-sort chunks | local | — | — | `[820, 512]`, source order |
| B9 | all-gather-v → reduce-scatter-v (tokens + probs) | TP {0,1} | 400 rows | 420 rows | `[420, 512]`: **sums the two partial `dX` and `dp`**, keeps rank 0's rows |
| B10 | all-to-all → all-to-all (tokens + probs) | EP {0,2} | 200 rows → rank 2 | 180 rows ← rank 2 | `[400, 512]`, `dp` `[400]` |
| B11 | permutation 1 → scatter-add | local | — | — | `dX` `[200, 512]` (a token's 2 rows summed); `dprobs` `[200, 8]` |
| B12 | router | local | — | — | `dlogits [200, 8]` (+ aux / z-loss gradient from `MoEAuxLossAutoScaler`) → `dW_router` (partial: this rank's 200 tokens) and the router's share of `dX` |

Two things to notice:

* **B9 completes two TP matmuls at once.** fc1's input gradient and the
  probability gradient are both sums over the FFN dimension, which is split
  across the pair. The reduce-scatter that is the backward of Step F5's
  all-gather is exactly that sum. This is why the experts may not all-reduce
  on their own: the sum would happen twice.
* **What each weight gradient covers after backward (rank 0):**

  | Parameter | Gradient on rank 0 covers |
  |---|---|
  | E0–E3, half 0 (`fc1`, `fc2`) | every row routed to E0–E3 from **samples 0–7** (all of island A) |
  | Router `[8, 512]` | rank 0's 200 tokens: samples 0–3, positions 0–49 |
  | LayerNorms | the same 200 tokens |
  | Attention TP shard | samples 0–3, all positions (attention gathered S) |

---

## 7. Gradient sync after backward

`finalize_model_grads` (`distributed/finalize_model_grads.py`, ~651) runs, in
order:

1. `model_chunk.finish_grad_sync()` — the DDP bucket reduces over DP / EDP;
2. `_allreduce_non_tensor_model_parallel_grads` — TP all-reduce of every
   parameter tagged `sequence_parallel=True` (LayerNorms, the router).

DDP groups parameters into buffers by `(param dtype, grad dtype,
is_expert_parallel)`, where `is_expert_parallel = not param.allreduce`
(`distributed_data_parallel.py`, ~214 and ~756). Expert buffers get the EDP
group and a different scaling factor (~304–313):

```
average_in_collective = True:   dense  × 1          then AVG over DP  (÷ 4)
                                expert × EDP / DP   then AVG over EDP (÷ 2)   → net ÷ 4
average_in_collective = False:  dense  × 1/DP       then SUM over DP
                                expert × 1/DP       then SUM over EDP
```

For rank 0:

| Parameter | Reduced over | Net scaling | After sync, covers |
|---|---|---|---|
| Attention TP shard 0 | DP {0, 2, 4, 6} | ÷ 4 | samples 0–15 |
| LayerNorm, router | DP {0, 2, 4, 6} (÷ 4), then **sum** over TP {0, 1} | ÷ 4 | samples 0–15, both sequence halves |
| E0–E3, half 0 | EDP {0, 4} | **÷ 4, not ÷ 2** | samples 0–15 |

**Why experts divide by DP and not EDP.** The training loss is the mean of the
4 DP ranks' micro-batch losses, so every gradient must be
`(1/4) · Σ over the 4 micro-batches`. Rank 0's expert gradient already contains
the contributions of micro-batches 0 *and* 1 (samples 0–7), because the
all-to-all backward delivered them. Rank 4's covers micro-batches 2 and 3.
Summing over EDP {0, 4} therefore gives all 4 micro-batches, and the mean is
that sum ÷ 4. Dividing by EDP = 2 would make expert gradients EP = 2 times too
large.

**Why the router is summed over TP.** Rank 0's router saw positions 0–49 and
rank 1's saw positions 50–99 of the same samples; the full gradient is the sum.
Without the sum the two copies of the "replicated" router would drift apart.

---

## 8. Gradient norm, clipping and the optimizer step

Megatron builds **two** optimizers, dense and expert, chained together
(`optimizer/__init__.py`, ~915; `optimizer.py`, `ChainedOptimizer.get_grad_norm`,
~1875):

| Optimizer | Params | Norm all-reduced over | Rank 0's group |
|---|---|---|---|
| dense | everything with `allreduce = True` | MP = TP × PP | {0, 1} |
| expert | everything with `allreduce = False` | TP × EP × PP | {0, 1, 2, 3} |

* In the dense norm, parameters replicated across TP (LayerNorm, router) are
  counted only on TP rank 0 (`param_is_not_tensor_parallel_duplicate`), so they
  are not counted twice; TP shards are counted on every rank.
* The total is `sqrt(dense_norm² + expert_norm²)`.

After the sync, island B holds the same expert gradients as island A and every
TP pair holds the same dense gradients, so **all 8 ranks compute the same norm
and the same clip coefficient**. This is not cosmetic: if each rank clipped by
its local norm, ranks 0 and 2 — which hold different experts — would scale their
shared attention weights differently and the replicas would diverge.

The optimizer step is then local: each rank updates the parameters it holds.
With the distributed optimizer, optimizer state is additionally sharded over
DP (dense, 4 ways) and EDP (experts, 2 ways), and the gradient all-reduce
becomes a reduce-scatter followed by a parameter all-gather; the groups are the
same ones as above.

---

## 9. RNG streams

`model_parallel_cuda_manual_seed` (`tensor_parallel/random.py`, ~529), called
from `initialize._set_random_seed` with `seed' = seed + 100 · pp_rank`:

| Stream | Seed | Same across | Different across | Used for |
|---|---|---|---|---|
| default | `seed'` | TP, DP, EP | PP | replicated regions (dropout after a row-parallel reduce, …) |
| `model-parallel-rng` | `seed' + 2718 + tp_rank` | DP | TP | TP-sharded weight init and dropout |
| `expert-parallel-rng` | `seed' + 1024 + 100 · ep_rank + etp_rank` | EDP | EP, ETP | expert weight init, dropout inside experts |
| `data-parallel-rng` | `seed'` | — | — | data-parallel-specific draws |

In the example:

| Rank | default | model-parallel | expert-parallel |
|---|---|---|---|
| 0 | s | s+2718 | s+1024 |
| 1 | s | s+2719 | s+1025 |
| 2 | s | s+2718 | s+1124 |
| 3 | s | s+2719 | s+1125 |
| 4–7 | same as 0–3 | same as 0–3 | same as 0–3 (EDP replicas start identical) |

Because experts are initialized from the expert stream, a run with EP = 2 does
not start from the same expert weights as a run with EP = 1. With
`use_cudagraphable_rng` the tracker switches states with
`graphsafe_get_state` / `graphsafe_set_state`, which makes forking legal inside
a CUDA-graph capture.

---

## 10. The other dispatcher: all-gather

`MoEAllGatherTokenDispatcher` (`token_dispatcher.py`, ~247–386) replaces the
all-to-all + TP all-gather with **one all-gather over TP×EP**, and the TP
reduce-scatter + reverse all-to-all with **one reduce-scatter over TP×EP**.
Same example, rank 0:

| Step | Op | Group | Result on rank 0 |
|---|---|---|---|
| A1 | route locally (as F1) | local | `probs`, `routing_map` `[200, 8]` |
| A2 | all-gather hidden, probs, routing map | TP×EP {0,1,2,3} | `[800, 512]`, `[800, 8]`, `[800, 8]`: all of island A |
| A3 | keep local columns: `local_map = routing_map[:, 0:4]` | local | counts per expert over 800 tokens: **215, 195, 210, 200** (same as F5) |
| A4 | `tokens_per_expert.cpu()`, `num_out_tokens.item()` | — | **host sync** |
| A5 | permute | local | `[820, 512]` |
| A6 | experts (as F6) | local | `[820, 512]` partial |
| A7 | unpermute (no probs) | local | `[800, 512]`: partial contributions of half 0 of E0–E3 for **all** 800 tokens |
| A8 | reduce-scatter | TP×EP {0,1,2,3} | `[200, 512]`: sums the 4 partials (both halves of E0–E3 from ranks 0, 1; both halves of E4–E7 from ranks 2, 3), keeps rank 0's 200 tokens |

**Communication compared** (rows received per rank in the dispatch direction,
uniform routing, `T` tokens per rank):

| Dispatcher | Rows received | This example (T = 200, k = 2) | TP = 1, EP = 8, k = 2 |
|---|---|---|---|
| all-gather | `T · (TP · EP − 1)` | 600 | `7T` |
| all-to-all | `T · k · (EP − 1)/EP` (all-to-all) `+ T · k · (TP − 1)` (TP all-gather) | 200 + 400 = 600 | `1.75T` |

At small EP the two are comparable; as EP grows the all-gather sends every token
everywhere, which is why Megatron recommends `allgather` for EP = 1 (or very
large top-k) and `alltoall` otherwise. The all-gather dispatcher's collectives
have static shapes, but it still syncs with the host in A4.

---

## 11. Static shapes: drop-and-pad and CUDA graphs

The dropless all-to-all path is not capturable as a CUDA graph: its split sizes
depend on routing and must reach the host (Step F2). Megatron's answer is
**drop-and-pad**: `moe_expert_capacity_factor` plus
`moe_pad_expert_input_to_capacity`.

**Capacity** (`get_capacity`), per expert, per source rank:

```
capacity = ceil(T · k / E · capacity_factor) = ceil(200 · 2 / 8 · 1.0) = 50
```

**The router enforces it** (`apply_router_token_dropping`, `moe_utils.py`
~1133, called from `router.py` ~1179). With `drop_policy="probs"` each expert
keeps the 50 tokens of this rank with the highest probability; with
`pad_to_capacity` the map is *exactly* that top-50 mask, so an underfull expert
is filled with other tokens whose probability is 0. Rank 0:

| Expert | Routed | Kept | Dropped | Padding rows (prob 0) |
|---|---|---|---|---|
| E0 | 70 | 50 | 20 | 0 |
| E1 | 40 | 40 | 0 | 10 |
| E2 | 60 | 50 | 10 | 0 |
| E3 | 50 | 50 | 0 | 0 |
| E4 | 45 | 45 | 0 | 5 |
| E5 | 55 | 50 | 5 | 0 |
| E6 | 40 | 40 | 0 | 10 |
| E7 | 40 | 40 | 0 | 10 |
| total | 400 | 365 | 35 | 35 → 400 rows |

**Every size becomes a constant**, on every rank, every step:

| Quantity | Dropless (this example, rank 0) | Drop-and-pad |
|---|---|---|
| rows after permutation 1 | 400 | 400 (`capacity × E`) |
| `input_splits` | [220, 180] | [200, 200] |
| `output_splits` | [220, 200] | [200, 200] |
| `output_splits_tp` | [420, 400] | [400, 400] |
| rows per local expert after the TP all-gather | 215, 195, 210, 200 | 200, 200, 200, 200 |
| permutation 2 | data-dependent chunk sort | fixed reshape `[tp·ep, E_local, cap] → [E_local, tp·ep, cap]` |
| GPU → CPU copy | yes, every layer | none |

The cost is accuracy and waste: a dropped row contributes nothing (a token
dropped from both of its experts leaves the MoE layer with output 0, only the
residual), and padding rows are computed and then multiplied by 0. In exchange
the whole MoE layer can be captured (`CudaGraphModule.moe`: "drop-and-pad MoE
layers only"). The other options are partial capture (`moe_router`,
`moe_preprocess`: everything up to the all-to-all) and the flex dispatcher
(DeepEP / HybridEP / NCCL-EP), whose fused kernels keep the counts on the device.

---

## 12. Every collective in one table

One MoE layer, one micro-batch, from rank 0's point of view (dropless
all-to-all dispatcher), followed by the per-step gradient sync. Rows are 1 KiB
(bf16, H = 512); prob rows are 4 B (fp32).

| Phase | Collective | Group | Size (rank 0) |
|---|---|---|---|
| fwd F1 | all-reduce of aux-loss counts | TP {0,1} | 8 ints |
| fwd F2 | all-gather of per-expert counts | TP×EP {0,1,2,3} | 8 ints out, 24 in |
| fwd F2 | GPU → CPU copy (host sync) | — | 3 small tensors |
| fwd F4 | all-to-all tokens + probs | EP {0,2} | 180 rows out, 200 in |
| fwd F5 | all-gather-v tokens + probs | TP {0,1} | 420 out, 400 in |
| fwd F7 | reduce-scatter-v | TP {0,1} | 400 out, 420 in |
| fwd F8 | all-to-all | EP {0,2} | 200 out, 180 in |
| bwd B2 | all-to-all | EP {0,2} | 180 out, 200 in |
| bwd B3 | all-gather-v | TP {0,1} | 420 out, 400 in |
| bwd B9 | reduce-scatter-v tokens + probs | TP {0,1} | 400 out, 420 in |
| bwd B10 | all-to-all tokens + probs | EP {0,2} | 200 out, 180 in |
| step | bucket reduce, dense params | DP {0,2,4,6} | all dense grads |
| step | bucket reduce, expert params | EDP {0,4} | all expert grads |
| step | all-reduce of `sequence_parallel` grads | TP {0,1} | LayerNorm + router grads |
| step | grad-norm all-reduce, dense | MP {0,1} | 1 float |
| step | grad-norm all-reduce, expert | TP×EP×PP {0,1,2,3} | 1 float |

Attention adds its usual TP+SP all-gather / reduce-scatter pairs over {0,1};
pipeline parallelism, if enabled, adds p2p sends between stages. EP ranks are
always in the same pipeline stage, so they run the same schedule and meet in
the same all-to-alls.

---

## 13. Code map

| Concept | Where |
|---|---|
| Expert rank generator and groups | `parallel_state.py`, `initialize_model_parallel` (~950–990, ~1511–1690) |
| Local experts of this rank | `transformer/moe/moe_layer.py` ~201–223 (`num_local_experts`, `local_expert_indices`) |
| MoE forward driver | `moe_layer.py`, `MoELayer.forward` (~703) |
| Router, aux loss, z-loss | `transformer/moe/router.py`, `_apply_aux_loss` (~586), z-loss (~900) |
| Aux-loss token reduction | `moe_utils.py`, `get_tokens_per_expert_and_token_count` (~284) |
| Split-size computation | `token_dispatcher.py`, `MoEAlltoAllTokenDispatcher.preprocess` (~515–636) |
| Host sync points | `token_dispatcher.py`, `_maybe_dtoh_and_synchronize` (~935) |
| Permutation 1 / un-permutation 1 | `moe_utils.py`, `permute` / `unpermute` |
| Permutation 2 | `moe_utils.py`, `sort_chunks_by_idxs` (~652); indices in the dispatcher `__init__` (~446–456) |
| All-to-all autograd | `tensor_parallel/mappings.py`, `_AllToAll` (~428) |
| Probabilities inside the expert | `transformer/moe/experts.py`, `bias_act_func` (~1103–1122) |
| Experts without their own TP comm | `extensions/transformer_engine.py`, `explicit_expert_comm` (~1387, ~2732) |
| Expert vs dense gradient buffers and scaling | `distributed/distributed_data_parallel.py` (~214, ~266–376) |
| TP sum of `sequence_parallel` grads | `distributed/finalize_model_grads.py`, `_allreduce_non_tensor_model_parallel_grads` (~507) |
| Dense + expert grad norm | `optimizer/__init__.py` (~915), `optimizer.py` `ChainedOptimizer.get_grad_norm` (~1875) |
| RNG streams | `tensor_parallel/random.py`, `model_parallel_cuda_manual_seed` (~529) |
| All-gather dispatcher | `token_dispatcher.py`, `MoEAllGatherTokenDispatcher` (~247) |
| Capacity, dropping, padding | `moe_utils.py`, `get_capacity` (~263), `apply_router_token_dropping` (~1133) |

