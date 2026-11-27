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
- [Phase 3 — Per-document zigzag and `all_gather`](#phase-3--per-document-zigzag-and-all_gather)
- [Phase 4 — Per-document ring attention (`p2p`)](#phase-4--per-document-ring-attention-p2p)
- [Phase 5 — MoE under packing](#phase-5--moe-under-packing)
- [Phase 6 — CUDA graphs](#phase-6--cuda-graphs)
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
| [0](#phase-0--kernel-feasibility) | A probe of PyTorch's variable-length attention kernels: log-sum-exp layouts, empty documents, the ring's block shapes, CUDA graph capture. Chapter 8's CP checker restored as a regression test | ✅ done |
| [1](#phase-1--the-packed-dataset) | `--packed-sequences`: document-aware packing with per-document targets, positions and `cu_seqlens`; a cross-rank dataset check; packing statistics | ✅ done |
| [2](#phase-2--the-packed-model-at-cp--1) | The model consumes packed batches at CP = 1, with TP, SP and DP: `PackedSeqParams`, RoPE from positions, document-masked `math` and varlen `sdpa` attention, a global per-token loss | planned |
| [3](#phase-3--per-document-zigzag-and-all_gather) | Context parallelism: every document split in zigzag order; `all_gather` attention with a document mask, as the reference | planned |
| [4](#phase-4--per-document-ring-attention-p2p) | `p2p` ring attention with chapter 8's block rules applied per document, in `math` and fused form | planned |
| [5](#phase-5--moe-under-packing) | MoE under packing: padding tokens, capacity and the router statistics | planned |
| [6](#phase-6--cuda-graphs) | `--cuda-graph` with packed inputs | planned |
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
| MoE | The router multiplies the aux and z-losses by their token counts in advance, so the finalize division cancels for them. Padding tokens are routed like any other | `transformer/moe/router.py` |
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
* `N` lives in a static scalar updated in place before each replay, like
  the aux-loss scale.
* `max_seqlen` is a Python constant, so no per-step integer is baked into
  the graph.

### Other components

* **SP** needs nothing new: it still splits the rank's `S/cp` tokens across
  TP.
* **MoE:** padding tokens are routed and count against expert capacity, as
  in Megatron's SFT path. Phase 5 decides whether that is documented or
  masked.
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

`tools/check_context_parallel.py` came back from chapter 8, where it had
been left untracked. It is the regression check for the unpacked CP path
while later phases change the code around it.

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

The packing statistics are printed after the dataset line. The existing
"Dataset:" line now says *packed* or *contiguous*; it used to call the
unpacked chunks "packed sequences" too.

### Checking it

[`tools/check_packed_dataset.py`](tools/check_packed_dataset.py) checks the
packed dataset against the unpacked layout of the same corpus. It rebuilds
the expected layout from first principles, without the packing code's
arithmetic: every corpus row is `tokens + [EOS]`, EOS appears nowhere else,
and the packed rows laid end to end are the unpacked stream with padding
inserted after each EOS. Over every row it checks:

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

Under `torchrun` it also checks that `verify_dataset_consistency` passes on
identical datasets and raises on every rank when rank 1's fingerprint is
off by one.

```bash
python -m tools.check_packed_dataset --seq-len 256 --pad-multiple 1 2 4 8
python -m tools.check_packed_dataset --seq-len 64 --pad-multiple 1 16
torchrun --standalone --nproc-per-node 2 -m tools.check_packed_dataset --pad-multiple 4
```

Every configuration in the table above passed, and so did the two-rank run.
Four deliberately broken datasets fail the check, each on the property it
breaks:

| Corruption | Reported |
| --- | --- |
| a `cu_seqlens` boundary moved by 4 tokens | boundaries differ from the document starts |
| EOS left predicting the next document's first token | labels differ |
| positions not reset per document | positions do not count from 0 within each part |
| a target on a padding position | labels differ |

**End to end.** On 4 GPUs at CP 2, `train.train --packed-sequences` builds
the dataset, passes the cross-rank check, prints the statistics and stops
with the phase 2 message. Each refusal fires with its message. An unpacked
DP 2 × CP 2 run trains as before, with every replica identical at the start
and the end.

### What is not wired up yet

The model does not consume packed batches yet, so `train.train` stops after
building the dataset rather than train on 4-tuples it would misread.
[Phase 2](#phase-2--the-packed-model-at-cp--1) removes the stop.

---

## Phase 2 — The packed model at CP = 1

*Planned.* The model trains on packed batches at CP = 1, alongside TP, SP
and DP:

* `PackedSeqParams`, threaded through the `Transformer`, the
  `TransformerBlock` and attention, with a static `max_seqlen` and
  document ids derived on the GPU;
* RoPE from `position_ids`;
* attention: a dense same-document causal mask on the `math` path, and on
  the `sdpa` path an autograd function over the varlen cuDNN, flash and
  memory-efficient kernels, chosen as chapter 8's `_fused_kernel` chooses,
  with the memory-efficient kernel's log-sum-exp conversion and per-block
  bound from phase 0;
* the per-token loss folded into the loss, with `N` all-reduced over
  DP × CP after the batch loads, and the logged loss the mean over real
  targets.

**Checking it.** A new `tools/check_packed_sequences.py` compares a packed
batch against every document run on its own, unpacked: logits, loss and
every gradient, in fp32 outright and in bf16 against the fp32 reference
with chapter 8's 2× rule, across TP, SP, DP and all six grad-sync
implementations. Negative controls: a mask that leaks across documents,
positions that are not reset, and the per-rank mean instead of the global
token mean.

---

## Phase 3 — Per-document zigzag and `all_gather`

*Planned.* Under CP, each document part is cut into `2·cp` chunks and CP
rank `r` keeps chunks `r` and `2cp − 1 − r` of every part, Megatron's
`thd_get_partitioned_indices`. Every rank then holds `S/cp` tokens and the
same share of every document, so the causal work stays balanced however the
row is divided into documents. `position_ids` and `labels` are split with
the same index. `all_gather` attention gathers K and V as in chapter 8 and
masks with the document rule. It is the reference for phase 4.

**Checking it.** Packed CP 2 and CP 4 against packed CP = 1 on the same data
(an explicit `--packed-seq-pad-multiple`), with the chapter 8 checks.

---

## Phase 4 — Per-document ring attention (`p2p`)

*Planned.* The ring of chapter 8 with its three block rules applied per
document: the own block is causal within each document's local chunks; a
lower rank's block contributes the early half of each of its documents; a
higher rank's block is seen by the late half of each of this rank's
documents. The half-blocks are gathers with precomputed indices, and the
output and gradient merges scatter back with `index_copy_` and `index_add_`.
Both the `math` block kernel and the fused varlen blocks.

**Checking it.** Against `all_gather`, with negative controls: whole-row
halves instead of per-document halves, and a ghost document handled as a
real one.

---

## Phase 5 — MoE under packing

*Planned.* Padding tokens are routed like real ones and take expert
capacity. This phase measures how much that matters on wikitext, and checks
the router's load-balancing statistics and the aux-loss scale under the
per-token loss.

---

## Phase 6 — CUDA graphs

*Planned.* `--cuda-graph` with packed inputs: static buffers for `labels`,
`position_ids` and `cu_seqlens`, the document tables built inside the graph,
and `N` in a static scalar. Checked by eager against graph training runs.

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
