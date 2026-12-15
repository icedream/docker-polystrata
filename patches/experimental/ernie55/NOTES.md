# ERNIE 5.5 Flash Preview: what the port had to know

Notes for anyone reading or re-implementing these patches. Everything here is about the architecture and the engine, so
the series can be judged without the machine it was written on.

## Geometry, from the pack's own metadata

| value | key | number |
| --- | --- | --- |
| layers | `block_count` | 43 |
| leading dense layers | `leading_dense_block_count` | 1 |
| embedding width | `embedding_length` | 4096 |
| attention heads | `attention.head_count` | 64 |
| key heads | `attention.head_count_kv` | 1 |
| sliding window | `attention.sliding_window` | 128 |
| compressed key width | `attention.key_length_swa` | 512 |
| MLA key length | `attention.key_length_mla` | 256 (192 nope + 64 rope) |
| MLA value length | `attention.value_length_mla` | 256 |
| q latent | `attention.q_lora_rank` | 1024 |
| kv latent | `attention.kv_lora_rank` | 512 |
| indexer | `attention.indexer.*` | 64 heads, 128 values, top-k 2048 |
| expert latent | `expert_latent_length` | 2048 |
| experts | `expert_count` / `expert_used_count` | 512 a layer / 10 |
| shared experts | `expert_shared_count` | 1 |
| residual streams | `hyper_connection.count` | 4 |
| situ betas | `activation.situ_*` | 4.0 and 25.0 |
| rope | `rope.*` | base 8e6, 64 turned, YaRN scaling for the compressed kind |
| compressor rope | `attention.compress_rope_freq_base` | 1.6e5 |
| logits | `logit_multimax` | 8 values |

`attention.compress_ratios` decides which kind a layer is: 128 for thirty-seven layers, 0 for six of them
(indices 7, 14, 21, 28, 35, 42), which are the MLA ones. No layer uses any other ratio.

## The forward pass, as the reference builds it

**Residual streams.** Each token carries four streams. A hyper-connection mixes them before the attention and before
the FFN, and writes back with a Sinkhorn-normalised combination; the output stage reads them with its own matrix before
the final norm.

**Two attention kinds.**
- *Compressed*: a query latent through `attn_q_a`/`attn_q_b`, a key of `attn_kv` normed and turned, a window ring of
  the last 128 positions, and rows compressed 128 positions to one by `attn_compressor_*` (a softmax over the block,
  followed by a norm and a turn at the block's first position). The head output is gated by a sigmoid of the q latent
  and taken to the residual width by a grouped low-rank pair.
- *MLA*: `attn_q_a` then a norm, `attn_q_b`, split into 192 values absorbed by `attn_k_b` into the 512-wide latent and
  64 rope values turned in place; the key is `attn_kv_a_mqa`'s output, its first 512 normed, its last 64 turned; one
  row a position for the whole context. Attention reads `[latent | rope]` as both key and value, and `attn_v_b` takes
  the latent a head at a time to 256 values; `attn_vha` mixes the heads, the sigmoid gate weighs them, `attn_output`
  returns to 4096. Attention scale is `1/sqrt(256)`, the pre-absorption width.

**The indexer, past 2176 rows.** MLA layers also build a 128-wide key a position (`indexer.attn_k`, a LayerNorm with
bias, then a half-split rope on its first 64 values) and score every row from `indexer.attn_q_b` applied to the normed
q latent (same rope) and `indexer.proj` as the per-head weights, scaled by `1/sqrt(128 * 64)`: the score is
`sum_h relu(q_h . k) * w_h`. The window's cells are forced to `+inf` before the selection, so the sliding window is
always attended, and the top `2048 + 128` rows are what attention reads. Below that count the reference is dense; this
port is too, which is what makes the two comparable at short context.

**Routed experts.** The router is one matrix with two halves: `probs = sigmoid(v0 . x) + sigmoid(v1 . x)`, the pick is
the top 10 of `probs + bias`, and a weight is that probability renormalised over the pick and scaled by the layer's
per-expert factor. The experts do not see the residual: `ffn_routed_down` takes the layer's input into the 2048-wide
latent, the experts run there (gate, up, situ, down back to 2048), `ffn_routed_norm` norms the sum and
`ffn_routed_up` widens it back to 4096. A shared expert runs beside them on the original input and its result is added.

**Logits.** Four ranges and four scales reshape them in place:
`l + t0*relu(r0 - l) + t1*relu(l - r1) + t2*relu(r2 - l)^2 + t3*relu(l - r3)^2`.

## What the engine had to be taught

- **A family's experts need not work in embedding widths.** `Engine::moe_in()` (the width the routed experts take and
  return) and `Engine::router_out()` (the router's outputs an expert) existed as embedding and expert counts. Both are
  virtual now, and every site that multiplied, copied, sized or staged at `n_embd_` or `n_expert_` follows them: the
  routed launches, the batched prompt path, the deferred sums, the expert pool, `--expert-gpu`'s slices, the expert
  stacks' shape checks, and the host copy of the router's scores.
- **`kv_alloc(bytes_per_row, positions_per_block)` takes how many positions one block of those bytes covers, not a row
  count.** A cache with one row a position passes 1. Passing a ring size reserves a single row and the store at the
  next position runs off the mapping, which presents as a page fault at the second token past it.
- **Every family must assign the per-layer arrays the engine reads.** `clamp_exp_` and `clamp_shexp_` were missed here:
  an empty vector is not a default, it is a null pointer read on the first expert call. A SwiGLU limit of `INFINITY` is
  the right value for an architecture that clamps only its shared expert.
- **A layer that is not recorded must still be legal inside a recorded step.** These MLA layers set `L.fixed = false`,
  because a recorded launch is sized for the positions a token can attend, which the indexer now bounds but did not
  before.
- **`--dump-layers` sets `rows_ = 1`.** It traces one token's stages and therefore hides any defect that needs a batch
  larger than one; it is a tracing tool, not evidence that a batched path works.

## What is still open

A single call cannot carry more than 512 rows: 640 faults whatever the context, and a 1706-token prompt that fails
below the indexer's threshold shows the defect is in the prompt-batch path rather than in the selection.
`--prompt-batch 512` is the working ceiling.

## How correctness was established, and how to re-establish it

Token for token against a llama.cpp build of the same architecture, greedy (`temperature 0`, `top_k 1`), on five
prompts of 24 tokens. Below 2176 rows the port reproduced two of them completely (24/24 and 14/14); the other three
diverge once each at a point where the reference's own top-1 margin is around one percent, which a 2-bit quantisation
flips on any floating-point reordering. At 2658 tokens, with the selection engaged, the port answers the same as the
reference. Any change should be re-checked the same way: greedy, short prompts for the dense path, and one prompt past
2176 rows for the indexer.
