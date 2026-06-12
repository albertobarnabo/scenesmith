"""Behavior eval: does the model produce runnable, house-style Manim code?

For each prompt (held-out in-distribution + novel hand-written), generate with
the model, extract code, push it through the SAME render gate as the training
data, and score style adherence. Run once without --adapter-path (base) and
once with (tuned); compare the summary tables.

    .venv/bin/python scripts/eval_compare.py --name base
    .venv/bin/python scripts/eval_compare.py --name tuned --adapter-path adapters

Renders happen in parallel after all generations finish (generation owns the
GPU, rendering owns the CPU cores).
"""

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from verify import render_one  # noqa: E402

SYSTEM = (ROOT / "prompts/system.txt").read_text().strip()
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

STYLE_CHECKS = [
    ("house_palette", lambda c: all(k in c for k in ('BG = "', 'ACCENT = "', 'GOOD = "'))),
    ("bg_color_set", lambda c: "config.background_color" in c),
    ("subcaptions", lambda c: "add_subcaption" in c),
    ("house_font", lambda c: 'FONT = "' in c and "font=FONT" in c),
    ("no_deprecated", lambda c: not re.search(
        r"\b(ShowCreation|TextMobject|TexMobject|TexText|get_graph)\b", c)),
    ("no_latex", lambda c: not re.search(r"\b(MathTex|TexText)\b|(?<![\w.])Tex\(|\bTitle\(", c)),
    ("fadeout_ending", lambda c: re.search(r"FadeOut\(m\)\s*for m in self\.mobjects", c) is not None),
]


def extract_code(text):
    # Qwen3's chat template wraps assistant turns in (empty) think blocks;
    # the tuned model reproduces them. They are not part of the code.
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    m = FENCE_RE.findall(text)
    if m:
        return max(m, key=len).strip() + "\n"
    # already-bare code (what the tuned model should produce)
    return text.strip() + "\n"


def load_prompts():
    prompts = []
    holdout = ROOT / "data/out/holdout.jsonl"
    if holdout.exists():
        for line in holdout.read_text().splitlines():
            r = json.loads(line)
            prompts.append({"id": f"indist-{r['id']}", "prompt": r["description"]})
    novel = ROOT / "eval/prompts_novel.txt"
    if novel.exists():
        for i, line in enumerate(p for p in novel.read_text().splitlines()
                                 if p.strip() and not p.startswith("#")):
            prompts.append({"id": f"novel-{i:02d}", "prompt": line.strip()})
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run label, e.g. base / tuned")
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="cap prompt count (0 = all)")
    args = ap.parse_args()

    from mlx_lm import load, generate

    prompts = load_prompts()
    if args.limit:
        prompts = prompts[: args.limit]
    if not prompts:
        sys.exit("no prompts found — run data/build_splits.py first")

    print(f"[{args.name}] loading {args.model}"
          + (f" + adapter {args.adapter_path}" if args.adapter_path else ""))
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)

    rows = []
    for i, p in enumerate(prompts):
        chat = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["prompt"]}]
        text = generate(model, tokenizer,
                        prompt=tokenizer.apply_chat_template(chat, add_generation_prompt=True),
                        max_tokens=args.max_tokens, verbose=False)
        code = extract_code(text)
        rows.append({"id": p["id"], "prompt": p["prompt"], "raw": text, "code": code})
        print(f"  [{i + 1}/{len(prompts)}] generated {p['id']} ({len(code)} chars)")

    print(f"[{args.name}] rendering {len(rows)} generations on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(render_one, rows))
    ok_by_id = {rid: (ok, err) for rid, ok, err in outcomes}

    n_pass = 0
    style_totals = {name: 0 for name, _ in STYLE_CHECKS}
    for r in rows:
        ok, err = ok_by_id[r["id"]]
        r["renders"] = ok
        r["error"] = err
        n_pass += ok
        r["style"] = {}
        for name, check in STYLE_CHECKS:
            hit = bool(check(r["code"]))
            r["style"][name] = hit
            style_totals[name] += hit
        r["fenced_output"] = bool(FENCE_RE.search(r["raw"]))

    run_dir = ROOT / "eval/runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"{args.name}.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    indist = [r for r in rows if r["id"].startswith("indist")]
    novel = [r for r in rows if r["id"].startswith("novel")]
    print(f"\n=== {args.name} ===")
    print(f"render pass rate: {n_pass}/{n} ({100 * n_pass / n:.0f}%)")
    if indist:
        p = sum(r['renders'] for r in indist)
        print(f"  in-dist: {p}/{len(indist)} ({100 * p / len(indist):.0f}%)")
    if novel:
        p = sum(r['renders'] for r in novel)
        print(f"  novel:   {p}/{len(novel)} ({100 * p / len(novel):.0f}%)")
    for name, total in style_totals.items():
        print(f"  style/{name:15s} {total}/{n}")
    fenced = sum(r["fenced_output"] for r in rows)
    print(f"  raw output had markdown fences: {fenced}/{n}")
    print(f"details -> {out}")


if __name__ == "__main__":
    main()
