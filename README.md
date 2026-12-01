# Chapter 9 — Packed sequences

Up to chapter 8 the training data has been "packed" in the crudest sense:
every wikitext row, followed by an EOS token, is laid end to end, and the
stream is cut into fixed-length chunks. Nothing is wasted, but the documents
inside a chunk are not independent:

* a token **attends** to every earlier token of its chunk, including the end
  of an unrelated document before it;
* **positions** run straight through the chunk, so a document's first token
  might sit at RoPE position 180;
* the EOS that ends a document is **trained to predict** the first token of
  the next one, which is unpredictable by construction.

**Packed sequences** in Megatron's sense keep the dense, padding-free layout
and make documents independent inside it. Attention, positions and targets all
stop at document boundaries. Several short documents then share one sequence
at the cost of a single long one, with no cross-talk.

That changes more than the attention mask. The boundaries have to come from
the data loader. RoPE has to rotate by a per-document position. The loss
average has to count real targets, not positions. Context parallelism has to
split every document, not just every sequence, or the zigzag balance breaks.
And CUDA graphs need all of that in fixed shapes. The design follows
Megatron-LM's packed ("THD") path, which in turn relies on Transformer
Engine's variable-length attention. As in chapter 8, this chapter writes the
attention in PyTorch and keeps everything else as close to Megatron as it can.

## Contents

- [The phases](#the-phases)
- [How Megatron does it](#how-megatron-does-it)
  - [Boundaries as `cu_seqlens`](#boundaries-as-cu_seqlens)
  - [Component by component](#component-by-component)
  - [Same as Megatron, and different](#same-as-megatron-and-different)
  - [Decisions for this chapter](#decisions-for-this-chapter)
- [The design across the stack](#the-design-across-the-stack)
  - [Shapes and metadata](#shapes-and-metadata)
  - [Attention, per path](#attention-per-path)
  - [Loss and gradient sync](#loss-and-gradient-sync)
  - [RNG](#rng)
  - [CUDA graphs](#cuda-graphs)
  - [Other components](#other-components)
- [Phase 0 — Kernel feasibility](#phase-0--kernel-feasibility)
- [Phase 1 — The packed dataset](#phase-1--the-packed-dataset)
  - [A worked example](#a-worked-example)
  - [Targets](#targets)
  - [Positions](#positions)
  - [`cu_seqlens` and ghost documents](#cu_seqlens-and-ghost-documents)
  - [The pad multiple](#the-pad-multiple)
  - [A separate padding token](#a-separate-padding-token)
  - [Every rank builds the same dataset](#every-rank-builds-the-same-dataset)
  - [Flags and refusals](#flags-and-refusals)
  - [Checking it](#checking-it)
  - [What is not wired up yet](#what-is-not-wired-up-yet)
- [Phase 2 — The packed model at CP = 1](#phase-2--the-packed-model-at-cp--1)
  - [`PackedSeqParams`](#packedseqparams)
  - [RoPE](#rope)
  - [Attention](#attention)
  - [The per-token loss](#the-per-token-loss)
  - [Refusals](#refusals)
  - [Checking it](#checking-it-1)
  - [Resetting positions is invisible to RoPE](#resetting-positions-is-invisible-to-rope)
  - [Training runs](#training-runs)
- [Phase 3 — Per-document zigzag and `all_gather`](#phase-3--per-document-zigzag-and-all_gather)
  - [The per-document split](#the-per-document-split)
  - [`PackedSeqParams` under CP](#packedseqparams-under-cp)
  - [Attention over the gathered keys](#attention-over-the-gathered-keys)
  - [Counting targets after the split](#counting-targets-after-the-split)
  - [Refusals](#refusals-1)
  - [Checking it](#checking-it-2)
  - [Training runs](#training-runs-1)
- [Phase 4 — Per-document ring attention (`p2p`)](#phase-4--per-document-ring-attention-p2p)
  - [The three blocks, per document](#the-three-blocks-per-document)
  - [Half-blocks as gathers](#half-blocks-as-gathers)
  - [The `math` ring](#the-math-ring)
  - [The fused ring](#the-fused-ring)
  - [Checking it](#checking-it-3)
  - [Training runs](#training-runs-2)
- [Phase 5 — MoE under packing](#phase-5--moe-under-packing)
- [Phase 6 — CUDA graphs](#phase-6--cuda-graphs)
  - [What the graph sees](#what-the-graph-sees)
  - [One step function, eager and captured](#one-step-function-eager-and-captured)
  - [Checking it](#checking-it-5)
  - [Throughput](#throughput)
- [Phase 7 — Benchmarks](#phase-7--benchmarks)
- [Phase 8 — Documentation](#phase-8--documentation)
- [Background: chapter 8](#background-chapter-8)

---

## The phases

Each phase ends in something testable. The section of a phase is written in
full once that phase is done. Until then it says what the phase will do and
how it will be checked.

| Phase | What it adds | Status |
| --- | --- | --- |
| [0](#phase-0--kernel-feasibility) | A probe of PyTorch's variable-length attention kernels: log-sum-exp layouts, empty documents, the ring's block shapes, CUDA graph capture | ✅ done |
| [1](#phase-1--the-packed-dataset) | `--packed-sequences`: document-aware packing with per-document targets, positions and `cu_seqlens`; a cross-rank dataset check; packing statistics | ✅ done |
| [2](#phase-2--the-packed-model-at-cp--1) | The model consumes packed batches at CP = 1, with TP, SP and DP: `PackedSeqParams`, RoPE from positions, document-masked `math` and varlen `sdpa` attention, a global per-token loss | ✅ done |
| [3](#phase-3--per-document-zigzag-and-all_gather) | Context parallelism: every document split in zigzag order; `all_gather` attention with a document mask, as the reference | ✅ done |
| [4](#phase-4--per-document-ring-attention-p2p) | `p2p` ring attention with chapter 8's block rules applied per document, in `math` and fused form | ✅ done |
| [5](#phase-5--moe-under-packing) | MoE under packing: padding routed but kept out of the aux and z-losses, the router statistics over the whole batch | ✅ done |
| [6](#phase-6--cuda-graphs) | `--cuda-graph` with packed inputs | ✅ done |
| [7](#phase-7--benchmarks) | Packed against unpacked: attention work saved, throughput, long sequences with many documents | planned |
| [8](#phase-8--documentation) | Final pass over this README | planned |

---

## How Megatron does it

"Packed sequences" asks three things of the training stack, one per
problem in the introduction:

| Problem in the plain layout | Megatron's flag | What it does |
| --- | --- | --- |
| Attention crosses documents | `--reset-attention-mask` | A token attends only to earlier tokens of its own document |
| Positions run through the chunk | `--reset-position-ids` | Positions restart at 0 after every EOD |
| EOD predicts the next document | `--eod-mask-loss` | The loss is masked wherever the *input* token is EOD |

Newer Megatron bundles the three as
`--dataloader-inter-document-masking`.

### Boundaries as `cu_seqlens`

A dense `(S, S)` mask per sequence expresses the first rule, and Megatron's
`_get_ltor_masks_and_position_ids` in
`core/datasets/gpt_dataset.py` still builds one. But a mask tensor rules out
the fast fused kernels, and it is `O(S²)`. The packed path instead describes
the boundaries by their cumulative offsets, `cu_seqlens`, the format of
flash-attention's variable-length ("varlen") kernels. A sequence of 16 tokens
holding documents of 5, 3 and 8 tokens is

```
cu_seqlens = [0, 5, 8, 16]      document i is tokens cu_seqlens[i] : cu_seqlens[i+1]
```

and a varlen kernel computes causal attention inside each document, never
touching the cross-document blocks. Megatron calls this layout **THD**
(tokens, heads, head dim). A whole batch is flattened into one token
dimension, with one `cu_seqlens` covering every document of every sequence.

### Component by component

| Piece | What Megatron does | Where |
| --- | --- | --- |
| Pretraining data | `GPTDataset` keeps stream chunking. With inter-document masking it returns each sample's document boundaries as `cu_seqlens`, padded to a fixed length for collation, and positions reset per document. A document cut by a sample boundary is two documents, each starting at position 0 | `core/datasets/gpt_dataset.py` |
| SFT data | `SFTDataset` packs whole conversations. Each is padded to a multiple of `2·cp` (`padding_divisor`), the tail is padded, and padding gets loss mask 0 | `training/datasets/sft_dataset.py` |
| Batch | `flatten_batch_for_packed_sequences` turns `(mbs, S)` into `(1, mbs·S)` and merges the per-sample `cu_seqlens` into one global array | `core/utils.py` |
| CP split | Per document: Transformer Engine's `thd_get_partitioned_indices` gives CP rank `r` chunks `r` and `2cp − 1 − r` of *every document*, so each document must be divisible by `2·cp` | `core/utils.py` |
| Metadata | `PackedSeqParams(qkv_format="thd", cu_seqlens_q, cu_seqlens_kv, cu_seqlens_q_padded, cu_seqlens_kv_padded, max_seqlen_q, max_seqlen_kv)`. `pretrain_gpt.py` reads `max_seqlen` with `int(max_seqlen.item())`, a host sync every step | `core/packed_seq_params.py`, `pretrain_gpt.py` |
| RoPE | Ignores `position_ids` and recomputes every token's position from `cu_seqlens_padded`, including the per-document zigzag offsets under CP | `core/models/common/embeddings/rope_utils.py` (`_apply_rotary_pos_emb_thd`) |
| Attention | TE's `DotProductAttention` with `qkv_format="thd"` and a `padding_causal` mask. Under CP its ring (`AttnFuncWithCPAndKVP2P`) applies chapter 8's three block rules to every document at once, with `thd_read_half_tensor`, `thd_out_correction` and `thd_grad_correction` | `core/extensions/transformer_engine.py`, TE |
| Loss | `loss_func` returns `sum(loss · mask)` and the token count. With `--calculate-per-token-loss`, required for packing, DDP skips its `1/dp` scaling, and `finalize_model_grads` all-reduces the token count over DP × CP and multiplies every gradient by `1 / num_tokens` | `pipeline_parallel/schedules.py`, `distributed/finalize_model_grads.py` |
| MoE | The router multiplies the aux and z-losses by their token counts in advance, so the finalize division cancels for them. Given a `padding_mask`, padding tokens are still routed (except by the dropless HybridEP dispatcher) but are left out of both losses | `transformer/moe/router.py` |
| CUDA graphs | RL packing pads `cu_seqlens` to a fixed length by repeating the last boundary, which adds zero-length "ghost" documents, and uses a constant `max_seqlen` | `rl/sequence_packing_utils.py`, `transformer/cuda_graphs.py` |

### Same as Megatron, and different

**The same:** the three rules and the label convention of
`--eod-mask-loss`; `cu_seqlens` and varlen attention; positions reset per
document part; padding every document to a multiple of `2·cp`, and the
per-document zigzag split that relies on it; chapter 8's ring block rules
applied per document; a loss averaged over every real target across
DP × CP; ghost documents and a fixed `max_seqlen` for CUDA graphs; no new RNG
streams.

**Different:**

* **The batch stays `(B, S)`**, not Megatron's `(1, B·S)`. A document part
  never crosses a row, so nothing is lost by keeping rows, and every shape
  outside attention (SP's scatter, the CP split, the pipeline's buffers)
  stays as it is. The varlen kernels see a flattened view, with the row
  offsets added to `cu_seqlens`, inside attention only.
* **RoPE reads `position_ids`** from the dataset, split with the tokens
  under CP, instead of recomputing positions from `cu_seqlens`. The positions
  are the same, the code is a table lookup.
* **Padding sits inside each document**, so `cu_seqlens` equals
  `cu_seqlens_padded`. That is Megatron's SFT situation. There is no padding
  *between* documents.
* **The per-token normalization is folded into the loss**, not applied to
  the gradients in `finalize_model_grads`. All six gradient-sync
  implementations stay as they are; see
  [Loss and gradient sync](#loss-and-gradient-sync).
* **PyTorch's aten varlen kernels** (cuDNN, flash, memory-efficient) replace
  Transformer Engine's.
* **`max_seqlen` is a static bound**, so there is no host sync.
* **Every rank builds the dataset itself.** Megatron broadcasts the batch
  across TP; here every rank tokenizes and packs on its own, so packing must
  be deterministic, and a startup check confirms it is.
* **No dynamic CP, no DP-balanced packing scheduler, no padding between
  documents.**

### Decisions for this chapter

* **A document is one wikitext row**, a paragraph or a heading, plus its
  EOS. Whole articles run to thousands of tokens and would leave most rows
  holding a single fragment; paragraphs put about 3.5 documents in each row
  at `S = 256`, so the document mask matters on nearly every row.
* **Stream packing only.** Documents are laid end to end and cut at row
  boundaries, as Megatron's pretraining dataset does. A document longer than
  what is left of a row continues in the next row as a new document part.
  Bin packing, which never splits a document, is not implemented.
* **The per-token loss is folded into the loss** (above).
* **Pipeline parallelism is refused** with `--packed-sequences`. Chapter 8
  already put it out of scope, and packing would need `cu_seqlens` on every
  stage and the step's token count before the schedule runs.
* **Dropout:** the `sdpa` backend refuses dropout under packing. The `math`
  path keeps it. CP already requires `--dropout 0`.
* **Padding gets its own token id**, not EOS; see
  [phase 1](#a-separate-padding-token).

---

## The design across the stack

This is the plan the phases implement. Each phase's section records what was
actually built and what changed.

### Shapes and metadata

The dataset returns, per row, `input_ids`, `labels`, `position_ids` and a
fixed-width `cu_seqlens` ([phase 1](#phase-1--the-packed-dataset)). The
model receives them as a small `PackedSeqParams`-like dataclass, passed from
the `Transformer` through the `TransformerBlock` to `MultiHeadAttention`, as
Megatron does. It holds:

* the per-row `cu_seqlens`, and the batch-wide form for the varlen kernels
  (row `b`'s entries plus `b · S`);
* a static `max_seqlen`, the row length a kernel sees (`S`, `S/cp`, or
  `S/(2cp)` for a half-block), so nothing is read back to the host;
* tables derived on the GPU from `cu_seqlens` with static shapes: each
  token's document id (`searchsorted`) and, under CP, the early/late half
  indices the ring needs.

**RoPE** becomes `cos_cached[position_ids]`. Under CP, `position_ids` are
split with the same zigzag index as the tokens, so chapter 8's per-rank
cos/sin tables are not needed in packed mode.

### Attention, per path

| Path | `math` backend | `sdpa` backend |
| --- | --- | --- |
| CP = 1 | dense `(B, 1, S, S)` mask: same document and key position ≤ query position | the varlen fused kernel, causal |
| CP `all_gather` (the reference) | `(B, 1, S/cp, S)` mask over the gathered keys: same document, key position ≤ query position | the same mask in boolean form |
| CP `p2p` ring | each block gets chapter 8's rule, applied per document | varlen blocks: the diagonal is causal with local boundaries `cu / cp`; "early keys" and "late queries" blocks are non-causal with half boundaries `cu / (2cp)` |

On every rank, each document's early chunk is followed by its late chunk,
the layout Megatron and TE use. The ring's half-blocks are gathered with
precomputed index tensors, our `thd_read_half_tensor`, and merged and
accumulated with `index_copy_` and `index_add_`. A half-block is always
exactly half the local tokens, so the shapes stay static.

### Loss and gradient sync

A loss mask makes the per-rank mean wrong. Chapter 8 could average each
rank's mean because every rank held the same number of targets. With
masked EOS and padding, the counts differ between rows, between DP ranks,
and between the CP pieces of one row, so the mean of the means is no longer
the mean over targets. Megatron's fix and ours give the same gradient:

```
N      = number of real targets in the step, all-reduced over DP × CP
loss_r = (dp · cp / N) · Σ_{real targets on rank r} CE
sync:    (1 / (dp · cp)) · Σ_r ∇ loss_r  =  (1 / N) · Σ_{all real targets} ∇ CE
```

`N` is known as soon as the batch is loaded, so its all-reduce goes out
before the forward pass. The existing gradient sync still divides by
`dp · cp`, so the serial, coalesced, bucketed and overlapped
implementations, `--clip-from-buckets` and the fused SP sum need no change,
and there is no extra pass over the gradients. Megatron instead turns off
DDP's division and scales every gradient by `1 / N` in
`finalize_model_grads`. It then has to multiply the MoE aux losses by their
token counts so that division cancels for them. Here the aux losses keep
chapter 8's `cp` scale.

### RNG

Packing adds no RNG stream, but three things matter:

* **Packing must be deterministic and identical on every rank.** TP and CP
  ranks share a batch, and DP ranks shard one data order, but every rank
  builds the dataset on its own. Packing draws from no RNG at all, and the
  startup check of [phase 1](#every-rank-builds-the-same-dataset) compares
  the datasets across the world.
* **Dropout in the fused varlen kernels** would draw a philox seed and
  offset in the forward that the backward needs, and under TP it would have
  to run inside the tensor-parallel RNG fork. The `sdpa` path refuses
  dropout under packing instead. The `math` path keeps its existing,
  forked dropout.
* **Under CP and CUDA graphs** dropout is already 0.

### CUDA graphs

* `labels`, `position_ids` and the fixed-width `cu_seqlens` become static
  input buffers, copied into before each replay, like `input_ids`.
* Document ids and half indices are computed inside the graph from those
  buffers, with `searchsorted` and `arange`. Not with `repeat_interleave`
  without `output_size`, which syncs with the host.
* `N` is counted inside the graph from the static labels, and its
  all-reduce is captured with the rest
  ([phase 6](#phase-6--cuda-graphs) changed this from the original plan of
  a static scalar filled before each replay).
* `max_seqlen` is a Python constant, so no per-step integer is baked into
  the graph.

### Other components

* **SP** needs nothing new: it still splits the rank's `S/cp` tokens across
  TP.
* **MoE:** padding tokens are routed and count against expert capacity, as
  with Megatron's all-gather and all-to-all dispatchers, but the aux loss
  and z-loss see real tokens only ([phase 5](#phase-5--moe-under-packing)).
* **Checkpoints:** packed mode has one more vocabulary row (the padding
  token), so packed and unpacked checkpoints do not load into each other.

---

## Phase 0 — Kernel feasibility

The design depends on PyTorch's private variable-length attention ops doing
four things: returning a log-sum-exp the ring can merge, accepting a given
output and log-sum-exp in the backward, tolerating zero-length documents,
and surviving CUDA graph capture. Before writing any model code, a one-off
probe checked each of them on an H100 (torch 2.15, cuDNN 9.26) against an
fp32 per-document reference. It also tried the three block shapes of the
ring with per-document boundaries: the square causal diagonal, all queries
against half of each document's keys, and half of each document's queries
against all keys.

| Kernel | Ops | Result |
| --- | --- | --- |
| cuDNN (bf16) | `_cudnn_attention_forward` / `_backward` | Every case matches at normal bf16 error, about 2e-3. Log-sum-exp is `(H, T)`. Ghost documents work. Captures, and replays correctly when the `cu_seqlens` values change between replays |
| flash (bf16) | `_flash_attention_forward` / `_backward` | The same as cuDNN |
| memory-efficient (fp32) | `_efficient_attention_forward` / `_backward` | Correct, with two constraints below |

The memory-efficient kernel, which chapter 8's fused ring uses in fp32:

* **Its log-sum-exp is padded per document**, `(num_docs, H, ⌈max_q / 32⌉ · 32)`,
  and its backward wants that layout back. Converting to and from `(H, T)`
  is a gather and a scatter by document id and offset, both static-shaped.
* **It refuses a `max_seqlen` larger than the tensor's token count**
  ("Invalid max_seqlen_k"). So each block's bound is the row length of that
  block's tensor, which is a true upper bound anyway.

cuDNN's causal mask is top-left aligned for varlen batches, which is right
for the square blocks, the only ones that use it. Torch's own `varlen_attn`
also prefers cuDNN on this GPU, so the kernel choice matches chapter 8's
`_fused_kernel`.

---

## Phase 1 — The packed dataset

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --context-parallel-size 2 --dropout 0
```

```
Dataset: 9,574 packed sequences of length 256 (vocab=50258)
Packing: 23,767 documents, 3.45 per row (max 24), padded to multiples of 4: 1.45% padding, 2.42% of targets ignored
--packed-sequences: the dataset is built, but the model does not consume packed batches yet (phase 2)
```

[`train/dataset.py`](train/dataset.py)'s `PackedTextDataset` has two layouts
of the same token stream, every non-empty row followed by an EOS:

* **Unpacked**, the default and unchanged: the stream is cut into
  `S + 1`-token chunks, and an item is `(input_ids, labels)`, the chunk
  without its last and first token.
* **Packed** (`--packed-sequences`): each row plus its EOS is one
  document. Every document is padded to a multiple of `pad_multiple`, the
  padded documents are laid end to end, and the stream is cut into rows of
  `S`. An item is `(input_ids, labels, position_ids, cu_seqlens)`.

The packing is vectorized NumPy over the whole stream of about 2.4 million
tokens, with no Python loop over documents or rows.

### A worked example

`S = 16`, pad multiple 4, and four documents (`E` is EOS, `P` padding):

| Document | Tokens | Length | Padded |
| --- | --- | --- | --- |
| A | `a1 a2 a3 a4 E` | 5 | 8 |
| B | `b1 b2 E` | 3 | 4 |
| C | `c1 … c8 E` | 9 | 12 |
| D | `d1 … d5 E` | 6 | 8 |

The padded documents start at 0, 8, 12 and 24 of the stream. Its 32 tokens
make two rows; C straddles the boundary:

```
            A                        B           C (part 1)
row 0   a1 a2 a3 a4 E  P  P  P    b1 b2 E  P    c1 c2 c3 c4
pos      0  1  2  3 4  5  6  7     0  1 2  3     0  1  2  3
label   a2 a3 a4 E  ·  ·  ·  ·    b2 E  ·  ·    c2 c3 c4 c5
cu_seqlens = [0, 8, 12, 16]

            C (part 2)               D
row 1   c5 c6 c7 c8 E  P  P  P    d1 d2 d3 d4 d5 E  P  P
pos      0  1  2  3 4  5  6  7     0  1  2  3  4 5  6  7
label   c6 c7 c8 E  ·  ·  ·  ·    d2 d3 d4 d5 E  ·  ·  ·
cu_seqlens = [0, 8, 16, 16]
```

`·` is `IGNORE_INDEX` (-100), which `F.cross_entropy` skips.

### Targets

A token's target is the next token **of its document**:

* **EOS gets no target.** Its successor is the next document's first token.
  This is `--eod-mask-loss`, which masks the loss wherever the input is EOD.
  The token *before* EOS keeps EOS as its target, so the model still learns
  where documents end.
* **Padding gets no target.** It also only ever follows an EOS or other
  padding, so under a causal, same-document mask no real token can see it.
* **A row's last token keeps its target when its document continues** in
  the next row: `c4 → c5` above. The targets are computed on the stream
  before it is cut, so the cut changes nothing. As in Megatron, `c5`'s row
  then starts afresh: `c5` cannot attend to `c1 … c4`.

On wikitext at `S = 256` with no padding, 0.98% of targets are ignored, all
of them EOS.

### Positions

Positions restart at 0 at every **document part**: at each document start
and at each row start. That is C's second part in the example, which starts
at position 0 in row 1. Megatron does the same, since its positions start at
0 for every sample and reset after every EOD. Padding positions just keep
counting; nothing reads them.

With RoPE and a document mask, the reset turns out not to change the
model's output at all, only its rounding. Phase 2 shows
[why](#resetting-positions-is-invisible-to-rope). It is kept because it
is the convention: inference starts every document at position 0.

### `cu_seqlens` and ghost documents

Each row's `cu_seqlens` lists its document parts' boundaries, from 0 to
`S`. Row 0 above has three parts, row 1 two. To give every row the same
shape, the array is widened to `max_docs + 1` entries, where `max_docs` is
the most parts any row has (24 on wikitext at `S = 256`, pad multiple 4).
The extra entries repeat `S`: zero-length "ghost" documents, as in row 1's
`[0, 8, 16, 16]`. The phase 0 probe confirmed that every varlen kernel
skips them. A fixed shape matters beyond collation: a CUDA graph replays one
shape, so a fixed width lets it replay any row.

The width is computed from the data, not set to its upper bound `S / pad_multiple + 1`.
The kernels launch work per document slot, and at long sequence lengths
the bound would be far wider than any real row.

### The pad multiple

Under CP, every document is split into `2·cp` chunks
([phase 3](#phase-3--per-document-zigzag-and-all_gather)), so every
document *part* must be a multiple of `2·cp` long. Padding each document
to a multiple of `pad_multiple` and requiring `S % pad_multiple == 0`
guarantees that: document starts and row starts are then both multiples of
`pad_multiple`, so every part between them is too. Megatron's SFT dataset
pads to the same `padding_divisor`.

**Why every document, and not just the end of each row?** At CP = 1 there
is nothing to pad: stream packing fills every row. Under CP, padding only
the row would mean zigzag-splitting the row as a whole, as chapter 8 does,
and then the split ignores where documents start and end. That is still
correct with a document mask, but the work stops being balanced. Take
`S = 16` at CP 2, with document A at positions 0–11 and B at 12–15, and
count the (query, key) pairs each rank computes:

| Split | Rank 0 | Rank 1 |
| --- | --- | --- |
| Whole row: rank 0 holds 0–3 and 12–15, rank 1 holds 4–11 | 20 | 68 |
| Per document: each rank gets an early and a late chunk of A and of B | 44 | 44 |

Splitting each document also keeps chapter 8's ring rules exact within
every document, so each ring block is half of every document, with fixed
shapes. The cost is the padding in the table below, which grows with CP.

`--packed-seq-pad-multiple` defaults to `2·cp`, or 1 without CP. Setting it
explicitly gives runs at different CP sizes the same data, so their loss
curves can be compared directly. The padding it costs on wikitext, with the
CP size each multiple is the default for:

| `S` | Pad multiple | Rows | Parts per row (max) | Padding | Targets ignored |
| --- | --- | --- | --- | --- | --- |
| 256 | 1 | 9,436 | 3.51 (30) | 0.00% | 0.98% |
| 256 | 2 | 9,482 | 3.49 (30) | 0.49% | 1.47% |
| 256 | 4 (CP 2) | 9,574 | 3.45 (24) | 1.45% | 2.42% |
| 256 | 8 (CP 4) | 9,776 | 3.35 (24) | 3.48% | 4.43% |
| 64 | 1 | 37,744 | 1.62 (12) | 0.00% | 0.98% |
| 64 | 16 (CP 8) | 40,367 | 1.44 (4) | 6.50% | 7.42% |

Wikitext paragraphs are short, so the padding grows quickly with CP. At
`S = 64` and CP 8, 6.5% of every row is padding. For comparison, the
unpacked layout has 9,399 rows at `S = 256`. They are `S + 1` tokens long,
since inputs and targets are both cut from the chunk, so the packed layout,
which carries targets separately, has slightly more rows even without
padding.

### A separate padding token

The tokenizer's `pad_token_id` is GPT-2's EOS, and `nn.Embedding` is
built with `padding_idx=pad_token_id`, which zeroes that row's gradient. In
the unpacked layout this quietly freezes the EOS embedding at its initial
value. Packed mode relies on EOS to end every
document, so padding gets a new id instead, `len(tokenizer)` = 50257, and
the vocabulary grows by one to 50258. The padding embedding is the one that
never trains, and it never needs to: padding is never a target and no real
token attends to it. Under TP the vocabulary is rounded up to a multiple of
`tp` as before. The unpacked layout is unchanged.

### Every rank builds the same dataset

Nothing broadcasts the data. Every rank tokenizes and packs the corpus
itself, then reads batches by index. The ranks of a TP or CP group must
therefore hold identical rows, and DP ranks identical rows in the same
order, or the `DistributedSampler`'s shards stop being a partition of the
data.

The packing uses no RNG, so it cannot drift between ranks or shift the RNG
streams that initialization and dropout draw from. To catch anything else
(a different tokenizer version, a stale cache), `PackedTextDataset.fingerprint()`
hashes every tensor an item is built from with BLAKE2b, and
[`verify_dataset_consistency`](train/distributed.py) compares the
fingerprints over the whole world right after the dataset is built:

```python
values = torch.tensor([fingerprint, -fingerprint], dtype=torch.int64, device=device)
dist.all_reduce(values, op=dist.ReduceOp.MAX)     # the max and the min, in one all-reduce
if values[0].item() != fingerprint or -values[1].item() != fingerprint:
    raise RuntimeError(...)
```

If any rank differs, the max or the min differs from every rank's own
value, so every rank raises, and none is left waiting in a later collective.
The check runs in the unpacked layout too.

### Flags and refusals

| Flag | Default | Meaning |
| --- | --- | --- |
| `--packed-sequences` | off | The packed layout. The help text names Megatron's equivalents |
| `--packed-seq-pad-multiple` | `2·cp`, or 1 | Pad every document to a multiple of this |

`_check_packed_sequence_args` in [`train/train.py`](train/train.py) runs
after the CP checks, before `setup()` and the dataset load, and refuses:

* a pad multiple below 1, or one that does not divide `--seq-len`;
* under CP, a pad multiple that is not a multiple of `2·cp`;
* pipeline parallelism;
* `--attention-backend sdpa` with dropout.

Phase 2 added refusals for what later phases will support; see
[Refusals](#refusals). The packing statistics are printed after the dataset line. The existing
"Dataset:" line now says *packed* or *contiguous*; it used to call the
unpacked chunks "packed sequences" too.

### Checking it

The packed dataset was checked against the unpacked layout of the same
corpus, with the expected layout rebuilt from first principles rather than
from the packing code's arithmetic: every corpus row is `tokens + [EOS]`, EOS appears nowhere else,
and the packed rows laid end to end are the unpacked stream with padding
inserted after each EOS. Over every row it was checked for:

* **tokens:** the real tokens are the unpacked stream, in order, covering
  at least 99% of it, and padding only follows EOS or padding;
* **boundaries:** `cu_seqlens` starts at 0 and ends at `S`, ghost documents
  only appear at the end, its width is the fullest row's part count plus
  one, and its boundaries are exactly the row starts and the document starts
  (the first multiple of the pad multiple after each EOS);
* **divisibility:** every part is a multiple of the pad multiple;
* **positions:** they count from 0 within every part;
* **targets:** a real token's target is the next real token, except after
  EOS, and EOS and padding have none;
* **determinism:** building the dataset twice gives the same fingerprint.

On two ranks, `verify_dataset_consistency` passed on identical datasets and
raised on every rank when rank 1's fingerprint was off by one.

Every configuration in the table above passed, and so did the two-rank run.
Four deliberately broken datasets failed the check, each on the property it
breaks:

| Corruption | Reported |
| --- | --- |
| a `cu_seqlens` boundary moved by 4 tokens | boundaries differ from the document starts |
| EOS left predicting the next document's first token | labels differ |
| positions not reset per document | positions do not count from 0 within each part |
| a target on a padding position | labels differ |

**End to end.** At the end of phase 1, on 4 GPUs at CP 2,
`train.train --packed-sequences` built the dataset, passed the cross-rank
check, printed the statistics and stopped with the phase 2 message. Each refusal fires with its message. An unpacked
DP 2 × CP 2 run trains as before, with every replica identical at the start
and the end.

### What is not wired up yet

At the end of phase 1 the model did not consume packed batches, so
`train.train` stopped after building the dataset rather than train on
4-tuples it would misread. [Phase 2](#phase-2--the-packed-model-at-cp--1)
removed the stop.

---

## Phase 2 — The packed model at CP = 1

The model trains on packed batches at CP = 1, alongside TP, SP and DP. It
matches a per-document reference in every layout and with every
grad-sync implementation, and trains on wikitext with both backends.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --attention-backend sdpa --dropout 0 \
    --tensor-model-parallel-size 2 --sequence-parallel
```

What changed, by file:

| File | Change |
| --- | --- |
| [`model/packed_seq_params.py`](model/packed_seq_params.py) | New: `PackedSeqParams`, the batch's document structure |
| [`model/varlen_attention.py`](model/varlen_attention.py) | New: causal attention per document on the varlen fused kernels |
| [`model/transformer.py`](model/transformer.py), [`transformer_block.py`](model/transformer_block.py), [`attention.py`](model/attention.py) | `forward(..., packed_seq_params=None)`, passed down to attention |
| [`model/rotary_embedding.py`](model/rotary_embedding.py) | `RotaryEmbedding.at(position_ids)` |
| [`train/distributed.py`](train/distributed.py) | `count_global_targets`: the step's target count over DP × CP |
| [`train/trainer.py`](train/trainer.py) | `cross_entropy_sum`, `per_token_loss`; the packed batch, loss and logging |
| [`train/train.py`](train/train.py) | The phase 1 stop removed; refusals for later phases |
| [`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) | New: packed against every document run alone |

Without `packed_seq_params` every path is the chapter 8 code, unchanged.

### `PackedSeqParams`

The trainer wraps each batch's `cu_seqlens` and `position_ids` in a
`PackedSeqParams` and passes it to `model(input_ids, packed_seq_params=...)`.
The `Transformer` hands it through every `TransformerBlock` to attention,
as Megatron does. Everything else it offers is derived on the GPU with
static shapes, so nothing is read back to the host:

| Member | Shape | What it is |
| --- | --- | --- |
| `cu_seqlens` | `(B, max_docs + 1)` int32 | Each row's boundaries, from the dataset |
| `position_ids` | `(B, S)` | Restarting in every document, from the dataset |
| `max_seqlen` | Python int | The row length `S`: a bound on any document's length |
| `cu_seqlens_flat` | `(B · max_docs + 1,)` int32 | The boundaries over the flattened `B · S` tokens, for the varlen kernels |
| `attention_mask()` | `(B, 1, S, S)` bool | Same document and not later: the `math` path's mask |

Phase 3 adds the CP rank and size, and the members that depend on them
([`PackedSeqParams` under CP](#packedseqparams-under-cp)).

`cu_seqlens_flat` adds `b · S` to row `b`'s boundaries and drops each
row's final `S`, which is the next row's start. A row's ghost entries then
sit on the next row's start and stay zero-length. With the worked example
of [phase 1](#a-worked-example), the two rows `[0, 8, 12, 16]` and
`[0, 8, 16, 16]` become `[0, 8, 12, 16, 24, 32, 32]`.

`attention_mask()` finds each token's document with a `searchsorted` of
its index into the row's interior boundaries: document `i` holds the
tokens with `cu[i] ≤ t < cu[i + 1]`.

**`max_seqlen` is a bound, not the true maximum.** Megatron's
`pretrain_gpt.py` reads the true maximum with `int(max_seqlen.item())`,
which waits for the GPU on every step. The kernels only use it to size
their launch grid, so the row length works. The memory-efficient kernel
also refuses a bound above the total token count
([phase 0](#phase-0--kernel-feasibility)), and `S` never exceeds `B · S`.

### RoPE

`RotaryEmbedding.at(position_ids)` indexes the precomputed tables at every
token's position, `cos_cached[position_ids]`, and returns `(B, 1, S, d_head)`.
It broadcasts over the heads in the same `x · cos + rotate_half(x) · sin`
as before. Megatron's THD path instead recomputes each token's position
from `cu_seqlens`. Under SP, attention gathers the full sequence before
the projections, so the tables are for all `S` tokens either way.

### Attention

**`math`.** The `Transformer` turns `attention_mask()` into the additive
`(B, 1, S, S)` mask the scores already take (0 where visible, `−inf`
elsewhere), and the unmasked chapter 8 code runs as before, attention
dropout included. Every token sees at least itself, so no row of the
softmax is fully masked. The mask depends on the batch, so it is built
every step, where chapter 8's causal mask was built once.

**`sdpa`.** `varlen_attention` flattens `q`, `k` and `v` from
`(B, H, S, D)` to `(B · S, H, D)` and runs an autograd function over the
aten varlen ops, with `cu_seqlens_flat` as the boundaries of both queries
and keys. The kernel is the one chapter 8's `_fused_kernel` picks:

| Input dtype | Kernel | Ops |
| --- | --- | --- |
| bf16 / fp16, cuDNN SDPA enabled | cuDNN | `_cudnn_attention_forward` / `_backward` |
| bf16 / fp16, cuDNN SDPA disabled | flash attention 2 | `_flash_attention_forward` / `_backward` |
| fp32 | memory-efficient | `_efficient_attention_forward` / `_backward` |

The forward saves its output, log-sum-exp and dropout RNG state (unused at
`p = 0`), and the backward hands them straight back. At CP = 1 there is
one block, so the memory-efficient kernel's per-document log-sum-exp
layout never has to be converted. The ring of phase 4 will merge blocks,
and needs the conversion then. As in chapter 8's ring, autocast is turned
off inside, after casting `q`, `k` and `v` to its dtype: RoPE leaves `q`
and `k` in fp32 and `v` in bf16.

The output comes back as a `(B, H, S, D)` view of the kernel's
`(B · S, H, D)` result, which is already the `(B, S, H, D)` layout that
merging the heads wants, so that transpose costs no copy.

**Dropout.** The varlen kernels would draw their dropout mask from a philox
seed, which under TP would have to come from the tensor-parallel RNG fork.
Rather than wire that up, the `sdpa` path refuses attention dropout in
training. `train.py` refuses the flags, and attention raises if it is
reached anyway. The `math` path keeps its forked dropout.

### The per-token loss

Each rank sums the cross-entropy over its real targets
(`cross_entropy_sum`, with `ignore_index = −100`). The backward then starts
from `per_token_loss`:

```python
def per_token_loss(loss_sum, num_targets):
    replicas = get_data_parallel_world_size(with_context_parallel=True)   # dp · cp
    return loss_sum * (replicas / num_targets.clamp_min(1))
```

`num_targets` is the step's target count over DP × CP. The gradient sync
divides by `dp · cp` as always, which leaves `(1 / N) · Σ ∇ CE` over all
`N` targets ([the derivation](#loss-and-gradient-sync)). No grad-sync
implementation changed.

`count_global_targets` counts the targets as soon as the batch is on the
GPU and starts their all-reduce asynchronously, before the forward. The
trainer waits on it only just before `per_token_loss`. `wait()` makes the
compute stream wait, not the host, so the all-reduce overlaps the forward
and nothing synchronizes.

**Logging.** The logged loss is the mean over every real target since the
last log: each rank accumulates its loss sum and target count, and one
all-reduce of the pair gives their ratio. `tok/s` still counts every
position processed, padding and masked targets included, so it stays
comparable with unpacked runs. The unpacked logging path is unchanged.

### Refusals

`train.py` now also refuses `--packed-sequences` with what later phases
add:

| Combination | Until |
| --- | --- |
| `--context-parallel-size` > 1 | [phase 3](#phase-3--per-document-zigzag-and-all_gather) (`all_gather`), [phase 4](#phase-4--per-document-ring-attention-p2p) (`p2p`) |
| `--num-moe-experts` | [phase 5](#phase-5--moe-under-packing) |
| `--cuda-graph` | [phase 6](#phase-6--cuda-graphs) |

The `Transformer` refuses a padding `attention_mask` together with packed
sequences, and, in phase 2, packed sequences under CP.

### Checking it

[`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) builds
two models from the same seed:

* **The reference** runs every document of the batch on its own, as an
  ordinary unpacked sequence: plain causal attention, positions from 0.
  This is the chapter 8 code path, which packing does not touch.
* **The model under test** runs the packed rows in one forward, with their
  `PackedSeqParams`, and its loss is the trainer's own `per_token_loss`.

The batch is synthetic and different on every DP rank. Its rows cover the
edge cases: one document filling the row, many documents of one to three
units, and random cuts, with at least one ghost entry at the end of every
`cu_seqlens`. About 15% of targets are masked at random, plus every
document's last, so the DP ranks hold different numbers of targets.
Every rank checks:

* **logits:** the packed logits equal the reference's at every position;
* **loss:** the two sums over this rank's targets agree;
* **gradients:** the packed model's gradients, after the training code's
  own `sync_gradients`, equal the reference's summed over DP. The reference
  gradients get only the sequence-parallel sum over TP and are not
  averaged: they are already the answer.

As in chapter 8, fp32 must match to a relative max-element error of 2e-5.
bf16 is measured against the fp32 reference, and the packed model's error
must stay within 2× the bf16 reference's own. With `sdpa`, the fp32 pass
therefore checks the memory-efficient varlen kernel, and the bf16 pass
cuDNN, or flash with `--no-cudnn-sdpa`. Under SP every document length is
a multiple of TP, because each document is also a reference sequence,
which SP splits across TP.

```bash
torchrun --standalone --nproc-per-node 2 -m tools.check_packed_sequences [--attention-backend sdpa]
torchrun --standalone --nproc-per-node 4 -m tools.check_packed_sequences \
    --tensor-model-parallel-size 2 --sequence-parallel --attention-backend sdpa \
    [--grad-sync-impl fused] [--no-cudnn-sdpa] [--break leak] [--verbose]
```

Results on H100s, all with `S = 64` and 4 rows per DP rank unless noted
(rank 0 held 53 documents, or 32 under SP, where lengths are multiples of
TP). Every layout passed:

| Layout | Backend | fp32 worst error | bf16 error vs the reference's |
| --- | --- | --- | --- |
| DP 2 | `math` | 7.0e-7 | 1.00× |
| DP 2 | `sdpa` (efficient fp32, cuDNN bf16) | 1.6e-6 | 1.03× |
| TP 2 × DP 2 | `math` | 7.0e-7 | 1.02× |
| TP 2 + SP × DP 2, each of the six grad-sync impls | `sdpa` | 1.1e-6 | 1.00× |
| DP 4, cuDNN disabled (flash bf16) | `sdpa` | 1.1e-6 | 1.00× |
| DP 4, `S = 512`, 2 rows (275 documents on rank 0) | `sdpa` | 7.1e-7 | 1.02× |

The bf16 errors match the reference's almost exactly. A document's
attention is computed from the same keys in both, and the masked-out
scores contribute exact zeros.

**Negative controls.** `--break` feeds the packed model something wrong:

| `--break` | What it does | Result |
| --- | --- | --- |
| `leak` | Every row one document, so attention crosses documents | fails, `math` and `sdpa` alike: logits error 1.4, embedding gradient 0.93 |
| `mean` | Each rank's own mean loss instead of the global per-token mean | fails at DP 2: gradient errors about 2.5e-2 |
| `boundary` | Every boundary inside a row one token late | fails, `math` and `sdpa` alike: logits error 1.1, embedding gradient 0.96 |
| `positions` | Every token's position is its index in the row instead of restarting | passes, as it should (next section) |

`mean` only shows at DP > 1. At DP 1 the local count is the global
count, so the two losses are the same.

### Resetting positions is invisible to RoPE

The `positions` control was written to fail, and it passed in fp32 and
bf16, with `math` and `sdpa`. That is correct. RoPE rotates a query at
position `m` and a key at position `n` so that their score depends only on
`m − n`. With a document mask, every score is between two tokens of the
same document. Without the reset, a document's positions are shifted by a
constant, its start offset in the row. The constant cancels in `m − n`, so
every score is unchanged, and so is everything after it. Only the rounding
of `cos` and `sin` at larger angles differs.

So with RoPE, what makes documents independent is the attention mask
alone. The position reset is a convention: inference starts every
document at position 0, and models with absolute position embeddings
genuinely need it. Megatron resets positions, and so does this chapter.
The flip side is that the equivalence check cannot see the position
plumbing itself. A bug that shifted a whole document would go unnoticed,
because it is harmless. A bug that scrambled positions within a document
would be caught.

### Training runs

150 steps on wikitext with chapter 8's settings: `--seq-len 256
--num-layers 4 --d-model 256 --num-heads 8`, batch 8 per DP rank, bf16,
`--dropout 0` unless noted, and a pad multiple of 1 (no padding at CP = 1).
Loss at step 140, the last one logged:

| Run | `math` | `sdpa` |
| --- | --- | --- |
| Packed, DP 2 | 7.0316 | 7.0316 |
| Packed, TP 2 + SP × DP 2 | 7.0515 | 7.0514 |
| Packed, TP 2 + SP × DP 2, `--grad-sync-impl overlapped` | | 7.0514 |
| Packed, DP 2, `--dropout 0.1` | 7.0921 | refused |
| Unpacked, DP 2 | | 7.0278 |

* **The two backends agree** at every logged step, to 1e-4. They compute
  the same function, one with a dense mask and the other with the varlen
  kernels, so this is the training-scale version of the checker's result.
* **The overlapped grad sync matches `serial`** at every logged step, to
  all four printed digits, as the folded-in loss promised: the sync code
  did not change.
* **TP 2 + SP differs from DP 2** by about 0.02. That is not packing: TP
  draws the sharded weights from a different RNG stream, so the two start
  from different initial weights, as in chapter 8.
* **Packed and unpacked losses are not comparable.** They average over
  different targets: packed drops every EOS target and never predicts
  across a document boundary, and its rows are cut differently. Both
  curves fall at the same rate.
* **Dropout runs on the `math` path**, through the tensor-parallel RNG fork
  as before.

The final consistency check found every replica identical in every run,
across DP and, under TP, the replicated parameters across TP.

**Throughput** is measured here only as a sanity check; phase 7
benchmarks it properly. Global tokens per second, every position counted:

| Run | tok/s |
| --- | --- |
| Unpacked, `sdpa`, DP 2 | 334k |
| Packed, `sdpa`, DP 2 | 304k |
| Packed, `math`, DP 2 | 297k |

On this model, packed `sdpa` is about 9% slower than unpacked. Its
attention does less work, but at `S = 256` with `d = 256` attention is a
small part of the step. The packed path adds per-step costs: the copies
that flatten `q`, `k` and `v` for the varlen kernels, the boundary
tables, and the target-count all-reduce. Whether the saved attention work
pays for them at long sequence lengths is the question for phase 7.

---

## Phase 3 — Per-document zigzag and `all_gather`

Packed sequences train under context parallelism with
`--cp-comm-type all_gather`, alongside TP, SP and DP, on both backends.
Every document is split across the CP ranks in zigzag order. The packed
model matches the per-document reference at CP 2 and CP 4, and a CP 2 run
trains on the same curve as CP 1 to 1e-4. This path is the reference for
the ring of [phase 4](#phase-4--per-document-ring-attention-p2p).

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --dropout 0 \
    --context-parallel-size 2 --cp-comm-type all_gather [--attention-backend sdpa]
```

What changed, by file:

| File | Change |
| --- | --- |
| [`model/context_parallel.py`](model/context_parallel.py) | `packed_zigzag_indices`, `get_packed_batch_on_this_cp_rank`: the per-document split |
| [`model/packed_seq_params.py`](model/packed_seq_params.py) | The CP rank and size; local boundaries; the mask over the gathered keys |
| [`model/transformer.py`](model/transformer.py), [`attention.py`](model/attention.py) | Packed batches under CP take the `all_gather` path, with the document mask on both backends |
| [`train/trainer.py`](train/trainer.py) | The packed batch split per document; targets counted after the split |
| [`train/train.py`](train/train.py) | CP allowed with `all_gather`; `p2p` still refused |
| [`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) | CP layouts, a check of the split itself, the `keys` and `count` controls |

The unpacked CP path is chapter 8's, unchanged.

### The per-document split

Chapter 8 splits the row into `2·cp` chunks, and CP rank `r` keeps chunks
`r` and `2cp − 1 − r`: one early and one late, so every rank does the
same causal work. Applied to a packed row that balance is lost. Each
document's own causal triangle is what costs, and a whole-row split would
hand some ranks most of a long document's early tokens and others its
late ones. Megatron's `thd_get_partitioned_indices` (Transformer Engine)
applies the zigzag to **every document** instead, and so does this
chapter: each document is cut into `2·cp` chunks, and rank `r` keeps
chunks `r` and `2cp − 1 − r` of each, early half first.

With the worked example of [phase 1](#a-worked-example), the row
`[0, 8, 12, 16]` at CP 2: document 0 (8 tokens) has chunks of 2, document 1
and 2 (4 tokens each) chunks of 1.

| CP rank | Document 0 | Document 1 | Document 2 | Local `cu_seqlens` |
| --- | --- | --- | --- | --- |
| 0 | 0 1 · 6 7 | 8 · 11 | 12 · 15 | `[0, 4, 6, 8]` |
| 1 | 2 3 · 4 5 | 9 · 10 | 13 · 14 | `[0, 4, 6, 8]` |

Every rank holds `1 / cp` of every document, so its local boundaries are
the global ones divided by `cp`, and every rank's are the same. This is
why phase 1 pads every document to a multiple of `2·cp`
([the pad multiple](#the-pad-multiple)): each document must cut into
`2·cp` equal chunks. A ghost document has length 0 and stays length 0.

`packed_zigzag_indices(cu_seqlens, S, cp, r)` computes the `(B, S/cp)`
full-row index of each of rank `r`'s tokens, on the GPU and with no host
read: a `searchsorted` of every local position into the local boundaries
finds its document, and then

```python
chunk = (local_cu[doc + 1] - local_cu[doc]) // 2    # one of the 2·cp chunks
offset = token - local_cu[doc]                       # within this rank's share
late = offset >= chunk
chunk_index = torch.where(late, 2 * cp - 1 - r, r)
index = cu[doc] + chunk_index * chunk + offset - late * chunk
```

`get_packed_batch_on_this_cp_rank(cu_seqlens, input_ids, labels,
position_ids)` gathers all three with that index; at CP = 1 it returns
them untouched. `labels` are split with their tokens, so every target
stays with the position that predicts it. `position_ids` too, so RoPE
rotates each token by its position in its own document, wherever it
landed.

### `PackedSeqParams` under CP

`cu_seqlens` stays the **full** row's boundaries; `position_ids` is the
rank's `(B, S/cp)` share. The new members:

| Member | Shape | What it is |
| --- | --- | --- |
| `context_parallel_size`, `context_parallel_rank` | Python ints | 1 and 0 by default, the phase 2 case |
| `max_seqlen` | Python int | The local row length `S/cp` |
| `local_cu_seqlens` | `(B, max_docs + 1)` | `cu_seqlens // cp`: this rank's boundaries |
| `cu_seqlens_flat` | `(B · max_docs + 1,)` | Now built from the local boundaries, offset by `b · S/cp` |
| `global_indices(r)` | `(B, S/cp)` | Where rank `r`'s tokens sit in the full row (default: this rank) |
| `key_indices()` | `(B, S)` | The full-row index of every key, in the order `all_gather` returns them |
| `attention_mask()` | `(B, 1, S/cp, S)` bool | This rank's queries against every key: same document, not later |

At CP = 1 everything reduces to phase 2: the local boundaries are the
global ones, `global_indices()` is `0 … S − 1`, and so is `key_indices()`.

### Attention over the gathered keys

The `all_gather` path of chapter 8 gathers K and V over the CP group,
concatenated in CP-rank order, and each rank's piece in its own zigzag
order. Its unpacked causal mask already accounts for that order. The
packed mask must too. `attention_mask()` compares **full-row indices**: a
query at row index `q` sees a key at row index `k` when both are in the
same document and `k ≤ q`, where the keys' indices come from
`key_indices()`, rank 0's `global_indices` followed by rank 1's and so on.
For the example above, rank 0's keys are row indices
`0 1 6 7 8 11 12 15 2 3 4 5 9 10 13 14`.

Both backends take this mask: `math` as the additive `−inf` mask, `sdpa`
as the boolean mask to `scaled_dot_product_attention`. The varlen kernels
of phase 2 do not apply: a rank's queries are two separate chunks of each
document, and the keys are the whole document in gathered order, so
neither side is a run of contiguous documents. Phase 4 brings the varlen
kernels back, block by block in the ring. Dropout keeps phase 2's rule:
`math` applies it as in chapter 8, `sdpa` refuses it.

The `Transformer` checks that the batch was split for the model's CP size,
and refuses packed sequences under CP with any `cp_comm_type` other than
`all_gather`.

### Counting targets after the split

`count_global_targets` sums the target count over DP × CP, so each rank
must count only the targets it holds. The trainer therefore splits first
and counts after. Counted before the split, every CP rank would count the
whole row's targets, and the count would be `cp` times too large: the
gradients would come out `1 / cp` of the true ones. `per_token_loss` and
the gradient sync are otherwise unchanged from
[phase 2](#the-per-token-loss), since the derivation already ran over
DP × CP. The logged loss is the same ratio of sums, over DP × CP.

### Refusals

`--packed-sequences` with `--context-parallel-size` > 1 now needs
`--cp-comm-type all_gather`. The default, `p2p`, is refused until
[phase 4](#phase-4--per-document-ring-attention-p2p), which lifts it:

```
--packed-sequences: context parallelism needs --cp-comm-type all_gather (the p2p ring is not supported yet)
```

The pad multiple must still be divisible by `2·cp`, as in phase 1.

### Checking it

[`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) now
takes `--context-parallel-size` and `--cp-comm-type`. The reference is
unchanged: a CP = 1 model running every document alone. The model under
test runs this rank's per-document share of the packed rows. The checker
compares:

* **the split** itself: the CP ranks' indices tile every row exactly, and
  every rank holds `1 / cp` of every document;
* **logits** at this rank's tokens, picked from the reference with
  `global_indices()`;
* **loss**: the packed sums all-reduced over CP against the reference sum;
* **gradients**, after `sync_gradients`, against the reference's summed
  over DP.

The default pad multiple is `2·cp` (combined with TP under SP), so every
document splits evenly.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_packed_sequences \
    --context-parallel-size 2 [--attention-backend sdpa] \
    [--tensor-model-parallel-size 2 --sequence-parallel] [--break keys]
```

Results on H100s, `S = 64` and 4 rows per DP rank unless noted. Every
layout passed:

| Layout | Backend | Documents on rank 0 | fp32 worst error | bf16 error vs the reference's |
| --- | --- | --- | --- | --- |
| DP 2 (CP 1, regression) | `math` | 53 | 7.0e-7 | 1.00× |
| CP 2 × DP 2 | `math` | 20 | 9.8e-7 | 1.09× |
| CP 2 × DP 2 | `sdpa` | 20 | 1.3e-6 | 1.12× |
| CP 2 × DP 2, each of the six grad-sync impls | `math` | 20 | 1.0e-6 | 1.09× |
| CP 4 | `math` | 18 | 5.7e-7 | 1.15× |
| CP 4, `S = 512` | `sdpa` | 44 | 1.8e-6 | 1.26× |
| CP 2 × TP 2 + SP | `sdpa` | 20 | 1.4e-6 | 1.10× |

The bf16 ratios sit a little above phase 2's 1.00×: under CP the
attention runs over the keys in gathered order, with a dense mask, so its
bf16 rounding no longer follows the reference's exactly, as with
chapter 8's unpacked CP. They stay well inside 2×.

The chapter 8 checker, with packing off, still passes:
[`tools/check_context_parallel.py`](tools/check_context_parallel.py) at
CP 2 with `p2p` (1.6e-6, 1.37×) and `all_gather` (8.6e-7, 1.14×), and
CP 2 × TP 2 + SP with `p2p` (1.6e-6, 1.59×). The phase 2 layouts at
TP 2 + SP pass with all six grad-sync implementations, as before.

**Negative controls**, at CP 2 × DP 2 with `math` unless noted. Two are
new and specific to CP:

| `--break` | What it does | Result |
| --- | --- | --- |
| `keys` | The mask assumes `all_gather` returns the keys in row order, not rank order | fails, `math` and `sdpa`: logits error 1.3–1.4, loss 1.0e-2 |
| `count` | Targets counted before the split, so `cp` times too many | fails: every gradient off by exactly 0.50, the `1 / cp` predicted |
| `leak` | Every row one document | fails: logits error 1.0–1.2 |
| `boundary` | Every boundary inside a row one pad multiple late | fails: logits error 1.1–1.4; at CP 1 too, `math` and `sdpa` |
| `mean` | Each rank's own mean loss | fails: gradient errors 3e-2 to 0.13 |
| `positions` | Every token's position is its row index instead of restarting | passes, at CP 2 and CP 1, as it should ([phase 2](#resetting-positions-is-invisible-to-rope)) |

`keys` breaks only the order of the keys, not which keys are in the
document. That it fails at a logits error of 1.4 shows the order
matters: it is the one detail the gathered mask adds over phase 2.

The first version of the `positions` control failed at CP 2, with logits
errors of 0.2. That version gave each rank positions `0 … S/cp − 1`,
which are not row indices under CP: a rank's two chunks of a document are
not adjacent in the row, so the offsets between them came out wrong, and
the model was right to differ. Given each token's true row index, the
zigzag split of `0 … S − 1`, it passes as at CP 1.

### Training runs

200 steps on wikitext with the defaults: `--seq-len 256 --num-layers 4
--d-model 256 --num-heads 4`, batch 8 per DP rank, bf16, `--dropout 0`,
and `--packed-seq-pad-multiple 4` in every run, so the CP 1 and CP 2 runs
see the same packed rows. Loss every 40 steps:

| Step | DP 2, `math` | CP 2 × DP 2, `math` | DP 2, `sdpa` | CP 2 × DP 2, `sdpa` |
| --- | --- | --- | --- | --- |
| 40 | 9.9214 | 9.9213 | 9.9213 | 9.9213 |
| 80 | 8.3671 | 8.3671 | 8.3671 | 8.3671 |
| 120 | 7.1024 | 7.1024 | 7.1024 | 7.1024 |
| 160 | 6.8852 | 6.8852 | 6.8853 | 6.8852 |
| 200 | 6.8514 | 6.8514 | 6.8514 | 6.8515 |

All four agree to 1e-4 at every logged step. CP 2 splits each document
over two ranks and gathers it back for attention, and the global batch is
the same, so it computes the same function as CP 1 and only the rounding
differs. TP 2 + SP × DP 2 on the same data ends at 6.8810, about 0.03 higher.
An offset shows with packing off too (10.7636 against 10.6852 at
step 20), so it is TP's different initial weights, as in phase 2.

**Throughput**, global tokens per second, as a sanity check only:

| Run | `math` | `sdpa` |
| --- | --- | --- |
| DP 2, 2 GPUs | 275k | 295k |
| CP 2 × DP 2, 4 GPUs | 244k | 249k |

CP 2 on twice the GPUs is slower than CP 1. At `S = 256` the model is
small enough that the all-gathers and the dense `(S/cp) × S` masked
attention cost more than the halved per-rank work saves; `sdpa` also
loses the varlen kernels under CP. CP is for sequences too long for one
GPU, which phase 7 measures.

---

## Phase 4 — Per-document ring attention (`p2p`)

Packed sequences now train under chapter 8's `p2p` ring, the default
`--cp-comm-type`, on both backends and alongside TP, SP and DP. Each ring
step applies chapter 8's block rule to every document at once. The packed
model matches the per-document reference at CP 2 and CP 4, and a ring run
trains on the same curve as `all_gather` and CP 1, to 1e-4.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --dropout 0 --context-parallel-size 2 [--attention-backend sdpa]
```

What changed, by file:

| File | Change |
| --- | --- |
| [`model/packed_ring_attention.py`](model/packed_ring_attention.py) | New: the per-document ring, a `math` and a fused (varlen) autograd function |
| [`model/packed_seq_params.py`](model/packed_seq_params.py) | The ring's tables: local document ids, half-block indices, halved boundaries, the `math` blocks' masks |
| [`model/attention.py`](model/attention.py), [`transformer.py`](model/transformer.py) | Packed batches under `p2p` go to the packed ring, with no mask from the `Transformer` |
| [`train/train.py`](train/train.py) | The `p2p` refusal removed |
| [`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) | The `halves` control; a NaN error now fails |
| [`tools/check_context_parallel.py`](tools/check_context_parallel.py) | A NaN error now fails |

The unpacked ring is chapter 8's, unchanged; the packed ring reuses its
transport (`_Ring`), its `math` block kernels and its log-sum-exp merge.

### The three blocks, per document

At ring step `i`, rank `r` holds the K/V block of rank
`src = (r − i) mod cp`. In chapter 8 the zigzag layout fixes which part of
that block `r`'s queries may see. Under the per-document split of
[phase 3](#the-per-document-split), every rank's local boundaries are the
same, `cu / cp`, so the block lines up document by document with `r`'s own
tokens, and the same rule holds inside every document:

| Block | Chapter 8 (one sequence) | Packed (every document) |
| --- | --- | --- |
| `src == r` (diagonal) | every query × every key, causal | causal inside each document of the local boundaries |
| `src < r` (early keys) | every query × the block's early half | every query × the early half of each of the block's documents |
| `src > r` (late queries) | `r`'s late half × every key | the late half of each of `r`'s documents × every key |

Within a document the argument is chapter 8's: `src`'s early chunk comes
before `r`'s early chunk when `src < r`, and its late chunk after `r`'s
late chunk. When `src > r`, both of `src`'s chunks lie between `r`'s two.
Every query of a block has at least one key, so no softmax row is empty.

With the row `[0, 8, 12, 16]` of phase 3 at CP 2, rank 0 holds row
indices `0 1 6 7 | 8 11 | 12 15` and rank 1 holds `2 3 4 5 | 9 10 | 13 14`.
At step 1:

* **rank 0** gets rank 1's block (`src > r`): its late halves, row indices
  `6 7 | 11 | 15`, see all of rank 1's tokens of the same document. Its
  early halves, `0 1 | 8 | 12`, see none of them.
* **rank 1** gets rank 0's block (`src < r`): all its queries see rank 0's
  early halves, `0 1 | 8 | 12`, of the same document, and none of
  `6 7 | 11 | 15`.

### Half-blocks as gathers

Each half-block is the early or late half of **every** document, which in
a row are not contiguous: rank 0's early halves above sit at local
positions `0 1 | 4 | 6`, the late halves at `2 3 | 5 | 7`. Megatron reads
them with TE's `thd_read_half_tensor`. Here
`PackedSeqParams.half_indices` holds them as index tensors, built on the
GPU from the local boundaries with a `searchsorted`:

| Member | Shape | What it is |
| --- | --- | --- |
| `local_document_ids` | `(B, S/cp)` | The document of each local token |
| `half_indices` | 3 × `(B, S/(2cp))` | Local positions of each document's early and late halves, and their documents |
| `half_indices_flat` | 2 × `(B · S/(2cp),)` | The same over the flattened tokens, for the varlen kernels |
| `cu_seqlens_half_flat` | `(B · max_docs + 1,)` | The half-blocks' boundaries: `cu_seqlens_flat // 2` |
| `ring_masks()` | 3 bool masks | The `math` blocks' masks, `True` where attention is not allowed |

Every document's local share is an even number of tokens (its length is a
multiple of `2·cp`), so a half-block is always exactly half the local
tokens and every shape is static. The halved boundaries are exact for
the same reason: every local boundary is even.

### The `math` ring

`_PackedRingAttention` is chapter 8's `math` ring over `(B, H, S/cp, D)`
blocks, with a document mask on every block and the half-blocks gathered
instead of sliced:

* **diagonal:** the whole block, masked to the same document and not later;
* **early keys:** K and V gathered at the early indices, `(B, H, S/(2cp), D)`,
  masked to the same document; the result merges into every row;
* **late queries:** Q gathered at the late indices, masked to the same
  document. Its result merges into the running output and log-sum-exp of
  those rows, gathered and then scattered back.

The backward follows the forward block by block, with the final output
and log-sum-exp as in chapter 8. The early-key gradients go back to their
K/V positions with `scatter_add_`, and the late-query gradients to their Q
positions the same way. The K/V gradient travels the ring with its block,
in fp32, exactly as in chapter 8.

### The fused ring

`_PackedRingAttentionVarlen` runs every block on the varlen kernels of
[phase 2](#attention) over the flattened `(B · S/cp, H, D)` tokens, so no
block needs a mask:

| Block | Queries, boundaries | Keys, boundaries | Causal |
| --- | --- | --- | --- |
| diagonal | all, `cu_seqlens_flat` | all, `cu_seqlens_flat` | yes |
| early keys | all, `cu_seqlens_flat` | early halves, `cu_seqlens_half_flat` | no |
| late queries | late halves, `cu_seqlens_half_flat` | all, `cu_seqlens_flat` | no |

The half-blocks are `index_select`s with the flat indices. The late
queries' results merge into their rows with `index_copy_`, and the
gradients accumulate with `index_add_`. `max_seqlen` is the static bound
of each side, `S/cp` or `S/(2cp)`, never more than the side's token count,
as the memory-efficient kernel requires
([phase 0](#phase-0--kernel-feasibility)).

**The log-sum-exp.** The ring merges every block's log-sum-exp into one
per token, `(T, H)` in fp32, and hands the final one back to each block's
backward. cuDNN and flash already return it per token, as `(H, T)`. The
memory-efficient kernel, which runs the fp32 pass, returns
`(docs, H, ⌈max_q / 32⌉ · 32)`, padded per document. Phase 2 never had to
touch that layout; the ring converts it both ways, with each query
token's `(document, offset)` from a `searchsorted` of its boundaries: a
gather after the forward, a scatter into a zero tensor before the
backward. The diagonal and early-key blocks share their queries'
boundaries, so they share one converted tensor; the late queries get
their own.

As in chapter 8's fused ring, the backward takes the output in the input
dtype, since that is what the kernels accept. Each block's dropout RNG
state is kept from its forward and handed to its backward; at `p = 0` it
is never used.

### Checking it

[`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) with
`--cp-comm-type p2p` checks the ring against the per-document reference,
which is a stronger check than comparing it with `all_gather`. Results on
H100s, `S = 64` and 4 rows per DP rank unless noted. Every layout passed:

| Layout | Backend | fp32 worst error | bf16 error vs the reference's |
| --- | --- | --- | --- |
| CP 2 × DP 2 | `math` | 1.6e-6 | 1.12× |
| CP 2 × DP 2 | `sdpa` | 1.3e-6 | 1.18× |
| CP 2 × DP 2, each of the six grad-sync impls | `sdpa` | 1.3e-6 | 1.18× |
| CP 4 | `math` | 1.2e-6 | 1.31× |
| CP 4 | `sdpa` | 2.2e-6 | 1.11× |
| CP 4, `S = 512`, 2 rows (44 documents on rank 0) | `sdpa`, cuDNN | 1.5e-6 | 1.39× |
| CP 4, `S = 512`, 2 rows | `sdpa`, flash | 1.5e-6 | 1.20× |
| CP 2 × TP 2 + SP | `math` | 1.1e-6 | 1.17× |
| CP 2 × TP 2 + SP | `sdpa` | 1.2e-6 | 1.56× |

With `sdpa` the fp32 pass runs the memory-efficient kernel, so every
`sdpa` row also checks the log-sum-exp conversion. At CP 2, rank 0 only
meets late-query blocks and rank 1 only early-key blocks; CP 4 gives
every rank both. The flash runs use `S = 512` on purpose: at `S = 64`
every document is a few tokens, and flash and cuDNN then return
bit-identical results, so a flash run there proves only that the path
runs. On documents of tens to thousands of tokens their bf16 outputs
differ by up to 8e-3.

The chapter 8 checker, packing off, still passes: CP 2 `p2p` (1.6e-6,
1.37×) and `all_gather` (8.6e-7, 1.14×), and CP 4 `p2p` with `sdpa`
(1.5e-6, 1.50×).

**Negative controls** under the ring, at CP 2 × DP 2 with `math` unless
noted:

| `--break` | What it does | Result |
| --- | --- | --- |
| `halves` | Chapter 8's half-blocks: the halves of the row rather than of each document | fails: NaN with `math` (fully masked rows), logits error 1.1 with `sdpa` at CP 2 and 1.3 at CP 4 |
| `leak` | Every row one document | fails: logits error 1.0–1.2 |
| `boundary` | Every boundary inside a row one pad multiple late | fails: logits error 1.1–1.4 |
| `count` | Targets counted before the split | fails: every gradient off by exactly 0.50 |
| `mean` | Each rank's own mean loss | fails: gradient errors 3e-2 to 0.13 |
| `positions` | Positions run through the row | passes, `math` at CP 2 and `sdpa` at CP 4, as it should |

**The checker passed NaN.** The first `halves` run with `math` printed
`[ok]` with every error NaN: `nan > tolerance` is false. Both checkers
now fail unless the error is within tolerance (`not err <= tol`), which
NaN never is. Every pass reported in earlier phases had finite errors,
so none of them changes.

The plan also had a control that treats a ghost document as a real one.
It has no natural form here: a ghost has no tokens, so no index or mask
ever refers to one, and the only place it appears is in the varlen
kernels' boundaries. Those are exercised by every run above, since every
row of the checker's batch ends in at least one ghost entry.

### Training runs

200 steps on wikitext with the phase 3 settings (`--seq-len 256`,
batch 8 per DP rank, bf16, `--dropout 0`). CP 2 × DP 2 uses
`--packed-seq-pad-multiple 4`, like the phase 3 runs it is compared with;
CP 4 uses 8. Loss every 40 steps:

| Step | CP 2 `p2p`, `math` | CP 2 `p2p`, `sdpa` | phase 3: CP 1 and CP 2 `all_gather` | CP 4 `p2p`, `sdpa` | CP 4 `all_gather`, `sdpa` |
| --- | --- | --- | --- | --- | --- |
| 40 | 9.9214 | 9.9213 | 9.9213–9.9214 | 9.9541 | 9.9541 |
| 80 | 8.3671 | 8.3671 | 8.3671 | 8.4114 | 8.4114 |
| 120 | 7.1024 | 7.1024 | 7.1024 | 7.1605 | 7.1606 |
| 160 | 6.8852 | 6.8852 | 6.8852–6.8853 | 6.9520 | 6.9519 |
| 200 | 6.8515 | 6.8514 | 6.8514–6.8515 | 6.9252 | 6.9251 |

The ring follows `all_gather` and CP 1 to 1e-4 at every logged step, on
both backends. CP 4 runs DP 1, a different global batch, so it has its
own curve. A packed CP 2 × DP 1 run with pad multiple 8 gives 9.9540 at
step 40, against CP 4's 9.9541.

A single-GPU run with the same data is not on that curve (9.9711 at
step 40), with or without packing: unpacked, one GPU gives 10.0127
against CP 2's and CP 4's 10.0013. That is chapter 8's loader. Without
`torch.distributed` there is no `DistributedSampler`, and
`DataLoader(shuffle=True)` draws a different order of rows.

**Throughput**, global tokens per second, as a sanity check only:

| Run | `p2p` `math` | `p2p` `sdpa` | `all_gather` `math` | `all_gather` `sdpa` |
| --- | --- | --- | --- | --- |
| CP 2 × DP 2 | 192k | 198k | 244k | 249k |
| CP 4 | | 86k | | 120k |

At `S = 256` the ring is slower than `all_gather`: it runs `cp` small
blocks one after another, plus gathers and scatters, where `all_gather`
runs one masked attention over `S/cp × S`. The ring's advantage is
memory, `O(S/cp)` K/V per rank rather than `O(S)`, which only pays at
sequence lengths this model does not reach. Phase 7 measures both at
long sequences.

---

## Phase 5 — MoE under packing

`--num-moe-experts` now works with `--packed-sequences`, with both
dispatchers, under TP, SP, CP (`all_gather` and `p2p`), DP and EP. Padding
tokens are still routed, as with Megatron's all-gather and all-to-all
dispatchers, but the load-balancing (aux) loss and the z-loss count real
tokens only. The packed model's gradients, and its logged aux loss, match a
per-document reference whose router losses are computed once over the whole
batch.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --dropout 0 --num-moe-experts 4 --context-parallel-size 2 \
    [--moe-token-dispatcher-type alltoall --expert-model-parallel-size 4]
```

What changed, by file:

| File | Change |
| --- | --- |
| [`model/transformer.py`](model/transformer.py) | In packed mode with MoE, `padding_mask = input_ids == pad_token_id`, passed to every block |
| [`model/transformer_block.py`](model/transformer_block.py) | Hands the mask to the MoE layer |
| [`model/moe/moe_layer.py`](model/moe/moe_layer.py) | Hands the mask to the router: whole under the all-gather dispatcher, this TP rank's shard under the all-to-all one |
| [`model/moe/router.py`](model/moe/router.py) | Aux loss and z-loss over real tokens; the z-loss divides by the stats group's real-token count |
| [`model/moe/moe_utils.py`](model/moe/moe_utils.py) | `valid` masks for `compute_aux_loss_scores`, `z_loss_func` and the compiled `route` |
| [`train/train.py`](train/train.py) | The MoE refusal removed |
| [`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) | MoE flags, padding in the batch, the whole-batch router losses in the reference, pinned routing, the `padding` and `zmean` controls |

### Padding is routed, but does not vote

Under packing every document is padded to the pad multiple with the
padding token of [phase 1](#a-separate-padding-token). Those tokens go
through the whole model. Their targets are `IGNORE_INDEX`, so the
cross-entropy ignores them. But the router sees them like any other token,
and two things follow:

* **Routing and capacity.** A padding token picks its top-k experts and
  takes their slots. Dropless, that only costs compute. With
  `--moe-expert-capacity-factor`, it can push a real token past an expert's
  capacity. On wikitext at `S = 256`, padding is 1.45% of all tokens at pad
  multiple 4 and 3.48% at 8
  ([phase 1](#the-pad-multiple)). That is also its share of the routed
  slots, since every token takes `topk` of them.
* **The router's losses.** The aux loss measures how evenly the batch's
  tokens spread over the experts, and the z-loss keeps the logits small.
  Padding is not data. A batch whose padding all lands on one expert is not
  unbalanced in any sense that matters, and padding's logits are not worth
  regularizing.

Megatron leaves the routing alone and fixes the losses. With a
`padding_mask`, `TopKRouter` zeroes padding's scores and selections in the
aux loss, counts only real tokens in its `T`, and averages the z-loss over
real tokens. Only the dropless HybridEP dispatcher also drops padding rows
from dispatch. This phase does the same for the all-gather and all-to-all
dispatchers: padding is routed and keeps its capacity, and the losses see
real tokens only.

**The mask.** The padding token id appears only as padding: the dataset
replaces it nowhere else, and unpacked runs never produce it (there,
`pad_token_id` is EOS, a real token). So the `Transformer` reads the mask
straight off its `input_ids`, `(B, S/cp)` on each CP rank, with no new
dataset field. Under the all-gather dispatcher the router sees all of the
rank's tokens, gathered back over SP. Under the all-to-all dispatcher with
TP it routes only its own SP shard, so `MoELayer` cuts the mask the way
the SP scatter cut the tokens: `chunk(tp, dim=1)[tp_rank]`.

### The aux loss over real tokens

Chapter 8's aux loss already spans the router's **stats group**: CP under
context parallelism, TP when the all-to-all dispatcher partitions the
sequence, or both. Every rank all-reduces its per-expert selection counts
and summed probabilities over that group, so the loss is the sequence's,
not the rank's. Packing changes only what is counted:

```
scores_t = softmax(logits_t) · valid_t        selections_t = topk_map_t ∧ valid_t
counts   = Σ_group Σ_t selections_t            T = Σ_e counts_e / topk
aux      = E · coeff / (topk · T²) · Σ_e counts_e · Σ_t scores_t,e
```

Every real token selects exactly `topk` experts, so `T`, the group's
real-token count, comes off the counts that are already all-reduced, with
no new collective. Megatron computes the same thing
(`num_valid_tokens = routing_map.sum() // topk`).

### The z-loss: one mean, not a mean of means

Each rank computes the z-loss over its own logits. Chapter 8 weights each
rank's mean by `1 / group size`, which is the group's mean only when every
rank holds the same number of tokens. That holds unpacked, but it does not
hold for real tokens once padding is masked: the padding sits at document
ends, so the CP chunks of one row, and the SP shards under the all-to-all
dispatcher, hold different numbers of real tokens.

Megatron keeps the `1 / group size` weighting with the padding masked, so
its z-loss is a mean of per-rank means. Here each rank divides its sum by
the **group's** real-token count, which one more scalar all-reduce provides:

```
z_r    = coeff · Σ_{real t on r} logsumexp(logits_t)²  /  Σ_group (real tokens)
```

The ranks' terms then add up to exactly the mean over the group's real
tokens, whatever the split. With no stats group (CP 1, and no
sequence-partitioned routing) the two forms are the same. The difference
under CP is small, but the checker sees it (the `zmean` control below).

**The scale.** Both losses still go through `MoEAuxLossAutoScaler` with
chapter 8's backward scale of `cp`, set by the trainer. Phase 2's
per-token loss is folded into the cross-entropy, and the gradient sync
still divides by `dp · cp`, so a side loss attached with scale `cp` ends
up averaged over DP, as before. Megatron instead multiplies both losses by
their token counts so that `finalize_model_grads`' division by `N` cancels
for them ([Loss and gradient sync](#loss-and-gradient-sync)). Nothing of
that is needed here.

**The compiled router** (`--moe-compile-routing`, CP 1 only, as in
chapter 8) takes the same mask. It only runs without a stats group, where
the local count is already the group's.

### Checking it

[`tools/check_packed_sequences.py`](tools/check_packed_sequences.py) with
`--num-moe-experts` adds an MoE layer to every block and padding to the
batch. Every document ends in 0 to 3 padding tokens (never all of it),
drawn from a separate generator so the non-MoE batch is unchanged. Their
targets, and the target of the token before them, are `IGNORE_INDEX`.

**The reference** still runs every document alone, but the router's
losses belong to the whole batch, not to a document. So a forward hook
keeps every router's inputs across the per-document calls. After the last
document, each router computes the aux loss and the z-loss once, over all
of the replica's real tokens. It uses the reference router's own stats
group, which is TP under the sequence-partitioned all-to-all dispatcher.
Both losses are sums over tokens, so the order of the documents does not
matter. They enter the reference loss divided by `dp`, as the trainer
averages them, and the per-layer logged aux values are compared too. The
reference's own routers run with coefficient 0, so they add nothing
themselves.

**Pinned routing.** Top-k is discontinuous: a token whose two best logits
nearly tie can pick a different expert in bf16 than in fp32, which moves
its gradients far more than rounding does. As in chapter 8's checker,
`_PinnedTopK` records every top-k choice in the fp32 pass and replays
it in the bf16 pass, separately for the reference and the packed model.
`--no-pin-routing` turns that off. The check then still passes at DP 2,
but bf16 errors grow from 1.3e-2 to 4.2e-2.

**Expert parallelism** is not in this checker. The reference would need
its own all-to-all and per-rank gradient corrections. EP is covered by
chapter 8's checker and by the training runs below.

Results on H100s, 4 experts, top-2, aux coefficient 0.1, z coefficient
0.01, `S = 64`, 4 rows per DP rank. Every layout passed:

| Layout | Dispatcher | Backend | fp32 worst error | bf16 error vs the reference's |
| --- | --- | --- | --- | --- |
| DP 2 | all-gather | `math` | 6.6e-7 | 1.01× |
| CP 2 × DP 2, `all_gather` | all-gather | `math` | 6.5e-7 | 1.20× |
| CP 2 × DP 2, `p2p` | all-gather | `math` | 1.1e-6 | 1.21× |
| CP 2 × DP 2, `all_gather`, each of the six grad-sync impls | all-gather | `math` | | passed |
| CP 2 × DP 2, `all_gather` | all-to-all | `sdpa` | 1.3e-6 | 1.20× |
| CP 4, `p2p` | all-gather | `math` | 8.5e-7 | 1.16× |
| TP 2 + SP × DP 2 | all-gather | `math` | 7.0e-7 | 1.15× |
| TP 2 + SP × DP 2 | all-to-all (sequence-partitioned) | `math` | 6.8e-7 | 1.14× |
| CP 2 × TP 2 + SP, `all_gather` | all-to-all (sequence-partitioned) | `math` | 6.8e-7 | 1.11× |
| CP 2 × TP 2 + SP, `p2p` | all-gather | `sdpa` | 1.0e-6 | 1.28× |

The logged aux loss matches as well, for example 6.9e-5 bf16 error at
DP 2, the same as the reference's own. Without MoE the checker still
passes at DP 2, CP 2 `p2p` and CP 2 × TP 2 + SP, and chapter 8's checker
still passes with MoE: all-gather, all-to-all at EP 4, and all-to-all
under TP 2 + SP.

**Negative controls:**

| `--break` | What it does | Result |
| --- | --- | --- |
| `padding` | The router ignores the mask, so padding counts in both losses | fails at DP 2 already: router weight gradient error 4.6e-2, logged aux 9e-4 to 1.9e-3; 6.6e-2 at CP 2 |
| `zmean` | Megatron's z-loss: each rank's mean over its real tokens, divided by the group size | fails under CP 2 (router gradients 3.1e-3, every upstream gradient ~8e-4) and under TP 2 + SP with the all-to-all dispatcher (2.4e-3); passes at DP 2, where there is no group, as it should |

### Training runs

200 steps on wikitext, the phase 4 settings plus 4 experts (top-2, the
default aux and z coefficients), `sdpa`, `--packed-seq-pad-multiple 8`.
Loss every 40 steps; runs in one column share data order and
initialization:

| Step | CP 2 `p2p` | CP 4 `p2p` | TP 2 + SP, all-to-all, CP 1 | TP 2 + SP, all-to-all, CP 2 | CP 2 × DP 2, all-gather | CP 2 × DP 2, all-to-all, EP 4 |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | 10.2694 | 10.2695 | 10.3755 | 10.3755 | 10.2356 | 10.2394 |
| 80 | 8.7537 | 8.7532 | 8.9104 | 8.9105 | 8.6676 | 8.6687 |
| 120 | 7.3134 | 7.3135 | 7.3942 | 7.3943 | 7.2495 | 7.2506 |
| 160 | 7.0056 | 7.0052 | 7.0444 | 7.0445 | 6.9406 | 6.9422 |
| 200 | 6.9592 | 6.9595 | 7.0024 | 7.0038 | 6.8524 | 6.8542 |

CP 2 and CP 4 agree to 5e-4, and the sequence-partitioned all-to-all
router agrees with itself at CP 1 and CP 2 to 1.4e-3, with routing in bf16
and every routing flip compounding over 200 steps. The all-gather dispatcher
under TP 2 + SP agrees across CP the same way (10.3711 and 10.3710 at step
40, 7.0025 and 7.0045 at step 200). EP 4 with the all-to-all dispatcher
tracks the all-gather run to 2e-3. The two dispatchers are not quite the
same model, since only the all-gather experts have an fc2 bias by default.
The logged aux loss settles near 1.00, its value for perfectly even
routing, in every run.

Each column of the table is its own curve, as in earlier phases: TP 2
shards its initialization differently from TP 1 (phase 3: 10.76 against
10.69 at step 20, unpacked as well), and DP 2 is a different global batch.
On one GPU, eager and compiled routing give 10.2823 and 10.2821 at step 40,
and 6.9044 and 6.9035 at step 200. One GPU is again off the multi-GPU
curve, because of chapter 8's loader ([phase 4](#training-runs-2)).

**Throughput** with MoE, global tokens per second at step 200, as a
sanity check: CP 2 × DP 2 126k with either dispatcher, CP 2 `p2p` 63k,
CP 4 `p2p` 51k, CP 2 × TP 2 + SP 49k, one GPU 91k (eager) and 92k
(compiled). At this size the MoE layers dominate. Phase 7 measures
packing's own cost.

---

## Phase 6 — CUDA graphs

`--cuda-graph` now works with `--packed-sequences`, in every layout that
chapter 8 graphs: DP, TP + SP, CP with `all_gather` or `p2p`, and MoE with
either graph-capable dispatcher. On both backends and in fp32, a graphed
run's logged losses match the eager run's to every printed digit.
The graph speeds the packed step up 1.75–2.3× on this model.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --packed-sequences --attention-backend sdpa --dropout 0 \
    --context-parallel-size 2 --cuda-graph
```

What changed, by file:

| File | Change |
| --- | --- |
| [`train/cuda_graph.py`](train/cuda_graph.py) | `GraphedForwardBackward` takes a step function and any tuple of static inputs and outputs, not just `(input_ids, labels) → loss` |
| [`train/trainer.py`](train/trainer.py) | `packed_step`: the packed forward and per-token loss, shared by the eager step and the graph |
| [`train/train.py`](train/train.py) | The `--cuda-graph` refusal removed |

Chapter 8's own graph checks still apply on top: dropout 0, bf16 or fp32,
a grad sync that does not fire from backward hooks, and for MoE grouped
GEMM with compiled routing or drop-and-pad.

### What the graph sees

A captured graph replays the kernels it recorded, reading the same
addresses with the same shapes, and nothing in it may read a value back
to the host ([chapter 8](optimization5-CudaGraphs.md)). For packing that
means:

* **Four static inputs.** `input_ids`, `labels`, `position_ids` and
  `cu_seqlens` are copied into the graph's buffers before each replay.
  The trainer splits the batch for CP first, so the graph sees this rank's
  `(B, S/cp)` tokens and the full row's boundaries. The dataset pads
  every row's `cu_seqlens` to one width for the whole run
  ([ghost documents](#cu_seqlens-and-ghost-documents)), so the copy always
  fits.
* **The tables are built inside the graph.** `PackedSeqParams` is created
  inside the step, from the static buffers. Every table it derives (the
  flat varlen boundaries, the `all_gather` mask, the zigzag indices, the
  ring's half indices and masks, the memory-efficient kernel's
  log-sum-exp positions) is computed by kernels the graph recorded, so
  every replay rebuilds them from that step's boundaries. They are all
  `searchsorted`, `gather`, `arange` and comparisons with static shapes,
  and `max_seqlen` is a Python int, so nothing syncs.
* **The target count is inside the graph too.** The plan was to fill `N`
  into a static scalar before each replay. Counting inside the step is
  simpler and keeps the eager overlap: the count comes from the static
  labels, and its asynchronous all-reduce over DP × CP is captured like
  any other NCCL collective. `wait()` becomes a dependency of the loss in
  the graph, and the replay overlaps the all-reduce with the forward.
* **Two static outputs.** The step returns `(loss, loss_sum)`. The
  trainer's logging reads `loss_sum` after each replay, before the next
  one overwrites it, which the stream order guarantees.

The varlen kernels capture as [phase 0](#phase-0--kernel-feasibility)
found. cuDNN and flash replay correctly when the boundary values change.
The memory-efficient kernel of the fp32 runs captures too, and its
log-sum-exp conversions in the ring are static-shaped gathers and
scatters. The router's padding mask is computed from the static
`input_ids`, and its whole-batch statistics are an on-device all-reduce
([phase 5](#phase-5--moe-under-packing)), so MoE needed nothing new.

### One step function, eager and captured

`GraphedForwardBackward` used to take the model and a loss function and
hard-code `(input_ids, labels)` as its inputs. It now takes a step
function, `step(*inputs) → (loss, *outputs)`, and keeps one static buffer
per input and per output. It still adds autocast and the backward, and
the warmup, capture and replay logic is unchanged. The trainer has two
step functions: chapter 8's `unpacked_step`, and

```python
def packed_step(input_ids, labels, position_ids, cu_seqlens):
    packed_seq_params = PackedSeqParams(cu_seqlens, position_ids, cp_size, cp_rank)
    num_targets, num_targets_work = count_global_targets(labels, IGNORE_INDEX)
    logits = model(input_ids, packed_seq_params=packed_seq_params)
    loss_sum = cross_entropy_sum(logits, labels)
    if num_targets_work is not None:
        num_targets_work.wait()
    return per_token_loss(loss_sum, num_targets), loss_sum
```

The eager step calls the same function, so the graph and eager runs
execute the same code. In earlier phases the eager step built
`PackedSeqParams` and started the count during the host-to-device copy;
they now start a few calls later, at the top of the forward.

### Checking it

Each configuration trained 60 steps eagerly and 60 steps with
`--cuda-graph` (3 eager warmup steps, then capture, then 56 replays),
from the same seed, on wikitext with `--seq-len 256` and batch 8 per DP
rank. In every packed configuration, the loss logged every 10 steps is
the same in both runs to all printed digits, and so is the perplexity
(and the aux loss with MoE):

| Layout | Backend | Loss at step 60, eager and graph |
| --- | --- | --- |
| DP 2 | `sdpa` (cuDNN varlen) | 9.0237 |
| DP 2 | `math` | 9.0236 |
| DP 2, `--no-amp` | `sdpa` (memory-efficient varlen) | 9.0233 |
| TP 2 + SP × DP 2 | `sdpa` | 9.0332 |
| CP 2 × DP 2, `p2p` | `sdpa` (fused ring) | 9.0351 |
| CP 2 × DP 2, `p2p` | `math` | 9.0351 |
| CP 2 × DP 2, `all_gather` | `sdpa` | 9.0351 |
| DP 2, MoE 4 experts, all-gather dispatcher, compiled routing | `sdpa` | 8.9349 (aux 1.0138) |
| TP 2 + SP × DP 2, MoE, all-to-all drop-and-pad | `sdpa` | 9.0956 (aux 1.0091) |
| CP 2 × DP 2 `p2p`, MoE, all-to-all drop-and-pad | `sdpa` | 8.9428 (aux 1.0104) |

The unpacked chapter 8 run, for comparison, matches eager in the loss
but differs in the fifth digit of the perplexity. Packing did not change
that path.

**Why an exact match matters here.** Every replay after the capture uses
a different batch, with different boundaries. If any table were frozen
at capture, those steps would attend over the wrong documents. A
negative control (a one-off script, not part of the repo) shows that
would be visible: with `PackedSeqParams` always given the first batch's
`cu_seqlens`, the run leaves the true curve at once and ends at 9.0776
instead of 9.0237 (DP 2, `sdpa`), eager and graphed alike. A graph that
replayed stale boundaries could not have matched the eager run to every
digit.

### Throughput

Global tokens per second over the last 20 of 100 steps, `sdpa`, as a
sanity check; phase 7 benchmarks properly:

| Run | Eager | `--cuda-graph` | Speed-up |
| --- | --- | --- | --- |
| DP 2 | 298k | 522k | 1.75× |
| CP 2 × DP 2, `p2p` | 216k | 488k | 2.26× |
| TP 2 + SP × DP 2, MoE all-to-all drop-and-pad | 150k | 349k | 2.32× |

On this model the packed step is bound by kernel launches. Packing adds
many small kernels per layer and per step: the boundary tables, the
varlen flattening copies, the ring's gathers and scatters, the target
count. The graph submits all of them with one launch. Whether the gain
holds at long sequences, where attention dominates, is for phase 7.

---

## Phase 7 — Benchmarks

*Planned.* Packed against unpacked at the same sequence length: the
attention work the document mask saves, throughput with the varlen kernels,
and long sequences holding many documents under CP.

---

## Phase 8 — Documentation

*Planned.* A final pass over this README, with findings and how to run.

---

## Background: chapter 8

This chapter starts from chapter 8 (context parallelism), whose code it
inherits unchanged except where packing needs it. What later phases rely on:

* **The zigzag split.** Each sequence is cut into `2·cp` chunks, and CP
  rank `r` keeps chunks `r` and `2cp − 1 − r`, which balances causal
  attention across ranks.
* **Two CP attention variants.** `all_gather` gathers K and V and masks by
  real position. `p2p` passes K/V blocks around a ring, overlapped with
  compute. Between two ranks only three block shapes occur: the causal
  diagonal, all queries against a lower rank's early chunk, and the late
  queries against a higher rank's whole block.
* **Fused kernels.** `--attention-backend sdpa` runs the ring's blocks on
  the aten cuDNN, flash or memory-efficient ops, which return a
  log-sum-exp and take the final output and log-sum-exp in the backward.
* **Loss and gradients.** Each rank averages its own tokens, the gradients
  are summed over DP × CP and divided by `dp · cp`, and the MoE aux-loss
  scale is `cp`.
* **CUDA graphs** capture forward, loss and backward, with the CP split done
  before the batch is copied into the graph's static inputs.

The chapter 8 walk-through lives in that chapter's README. Still in this
repository:

* [Megatron — MoE implementation](Megatron-MOE-Implementation.md)
* [Optimization 1 — segment broadcast](optimization1-SegmentBroadcast.md)
* [Optimization 2 — Triton segment-broadcast kernel](optimization2-TritonKernelSegmentBroadcast.md)
* [Optimization 3 — gradient sync](optimization3-GradientSync.md)
* [Optimization 4 — compiled routing](optimization4-CompiledRouting.md)
* [Optimization 5 — CUDA graphs](optimization5-CudaGraphs.md)
* [CLI guide](cli-guide.md)
