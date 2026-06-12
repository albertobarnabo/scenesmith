# Scenesmith

A fine-tuned Manim animation generator: natural-language concept in, runnable
house-style Manim Community Edition code out. Qwen3-4B + LoRA via mlx-lm,
trained and evaluated entirely on a 16GB Apple Silicon machine.

The killer property: **outputs are mechanically verifiable**. Code either
renders to an MP4 or it doesn't, so one render gate (`data/verify.py`) guards
the whole pipeline — synthetic training data, harvested wild data, and eval
generations all pass through the same `manim -ql`-or-reject check.

Feeds the Algoscope teaching blog's Manim videos.

**Adapter on the Hub**: [albertobarnabo/scenesmith-qwen3-4b](https://huggingface.co/albertobarnabo/scenesmith-qwen3-4b)

## Pipeline

```
data/generate.py      12 parameterized scene families -> house-style candidates
data/harvest.py       official CE docs examples + 4 HF datasets -> wild candidates
                      (static filters: ManimGL-isms, LaTeX, external assets)
data/verify.py        THE render gate: manim -ql or reject (parallel)
data/build_splits.py  merge verified sets -> chat JSONL + token-length stats
training/lora.yaml    mlx_lm.lora config (Qwen3-4B-Instruct-2507-4bit)
scripts/eval_compare.py  base-vs-tuned render pass rate + style adherence
```

## House style

Dark slate (`#0e1116`), GitHub-dark accent palette, Menlo, no LaTeX (Pango
`Text` only — LaTeX isn't installed on the render machine), subtitles via
`add_subcaption`, one descriptive Scene class per file, fade-out ending.
Codified in `prompts/system.txt` (the training + deployment system prompt) and
in every synthetic template.

## Workflow

```bash
make data      # generate + verify synthetic
make harvest   # harvest + verify wild (then back-caption empty descriptions)
make splits    # build train/valid/holdout + token stats
make train     # mlx_lm.lora with training/lora.yaml
make eval      # base vs tuned comparison
```

## Results (v1 — 2026-06-12)

650-iter LoRA (rank 16, 14.7M params), 851 train examples (60% house-style
synthetic / 40% render-verified wild), val loss 1.117 → ~0.22.

![loss curve](training/loss.svg)

Render pass rate = generated code actually produces an MP4 (the same gate the
training data passed through). 43 eval prompts, greedy decoding:

| metric                    | base Qwen3-4B | tuned |
|---------------------------|---------------|-------|
| render pass, overall      | 6/43 (14%)    | **27/43 (63%)** |
| render pass, held-out in-distribution | 3/31 (10%) | **25/31 (81%)** |
| render pass, novel concepts | 3/12 (25%)  | 2/12 (17%) |
| house palette + bg + font | 0/43          | **39–43/43** |
| markdown fences in output | 43/43         | **0/43** |

The model nails the house style and its trained distribution; novel concepts
expose hallucinated API (`Text.add_cell`, `clear_updaters` misuse) — the v2
work item is broader family coverage + rejection sampling on novel prompts.

## Gotchas inherited from Fiduciary

- `mask_prompt: true` + an example truncated past its prompt offset = silent
  NaN loss. `max_seq_length` must exceed the longest tokenized example
  (`build_splits.py` prints it; `lora.yaml` must be updated to match).
- `mask_prompt` only trains on the final assistant turn — irrelevant here
  (single-turn data), but matters if multi-turn refinement data is added later.
