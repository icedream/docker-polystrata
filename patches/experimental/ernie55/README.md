# ERNIE 5.5 Flash Preview on PolyStrata (experimental)

A port of the `ernie5-5` architecture into `strata-poly`, so a 280B-A14B GGUF can be served by the engine the
site already builds. Kept here as a patch series because upstream carries no ERNIE support yet.

**Status: experimental, not wired into any variant.** `build.sh` globs `patches/*.patch` without recursing, so
nothing in this subfolder is applied to the `hip` or `cuda` variants. To use it, apply the series by hand or point a
patch count at it deliberately.

## Applying it

The series is generated onto the commit `build.env` pins (`UPSTREAM_SHA=88dcc0ab…`), so it applies without a rebase:

```sh
git clone https://github.com/simplexai-labs/PolyStrata
git -C PolyStrata checkout 88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d
git -C PolyStrata am "$OLDPWD"/patches/experimental/ernie55/*.patch
```

Verified by applying all seventeen onto the pin in a clean worktree: 9 files, +1130/−80, no conflicts.

## What it adds

| file | what |
| --- | --- |
| `engine/src/poly/ernie55.{cpp,hpp}` | the family: hyper-connections, the compressed-window attention, the latent routed experts, the MLA layers with their indexer, the output head and the logit shape |
| `engine/src/poly/engine.{cpp,hpp}` | `moe_in()` / `router_out()` hooks, so a family whose experts run in a latent and whose router has two halves is not measured in embedding widths |
| `engine/src/poly/expert_card.cpp` | the second card's expert slices take the same widths |
| `engine/src/poly/kernels.cu`, `kernels.hpp` | the head mix, group extract/merge, the multimax logit shape, the half-split rope, and the window's forced scores |
| `terminal/tools/strata_tokenizer.py` | `ernie5` pre-tokenizer mapped to the DeepSeek V3 rules it shares |

## What it needs

- The Xylolabs IQ2_XXS pack, five shards, 82.84 GB (`ERNIE-5.5-Flash-Preview-IQ2_XXS-0000N-of-00005.gguf`).
- A tokenizer pack built for it; the patch teaches the tool the `ernie5` pre-tokenizer, and the pack must be produced
  with it before the engine can tokenize.
- A card of at least ~10 GiB with host RAM for the rest of the experts: 21504 routed experts, of which a few thousand
  fit in VRAM at a time.

## State, measured

- **Correct below 2176 rows** (the reference is dense there): token-identical to llama.cpp on two whole generations,
  24/24 and 14/14, and at 2658 tokens the engine answers `17 times 23 is 391` with the indexer engaged.
- **One open defect**: a single call cannot carry more than 512 rows. 640 faults whatever the context, and the failing
  1706-token case is below the selection threshold, so it is the prompt-batch path rather than the indexer.
  `--prompt-batch 512` is the working ceiling.
- **Not a serving candidate on a 24 GB card.** Prefill at 2658 tokens measured 16.9 to 32.8 tok/s; decode sat at 0.6 to
  2 tok/s with VRAM pinned near full and the GPU idle in bursts, which places the cost in the host-side expert path and
  transfers. With 14B active parameters and no draft head to speculate with, the ceiling is single digits where the
  incumbent Qwen3.8-Flash-Next does 89.

`NOTES.md` in this folder carries what the port had to know: the geometry the pack declares, how the reference builds
each stage, the four engine contracts the port had to satisfy, the open defect, and how correctness was checked and can
be checked again.
