"""Build mlx-lm chat-format train/valid splits from verified examples.

Merges any number of verified JSONL files (synthetic + wild), drops rows with
empty descriptions (wild rows must be back-captioned first), shuffles, splits,
and reports tokenized length stats so training/lora.yaml's max_seq_length can
be set ABOVE the longest example — if truncation cuts past an example's prompt,
mask_prompt turns the loss into NaN and silently poisons the run.

Run with the project venv (needs the tokenizer via mlx-lm):
    .venv/bin/python data/build_splits.py data/out/verified_synth.jsonl \
        data/out/verified_wild.jsonl --out-dir data/out
"""

import argparse
import json
import random
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
SYSTEM = (PROMPTS / "system.txt").read_text().strip()
# Wild examples don't follow the house style; training them under the house
# prompt would teach the model that the style instructions are decoration.
# They get a contract-only prompt; deployment always uses the house prompt.
SYSTEM_PLAIN = (PROMPTS / "system_plain.txt").read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out-dir", default="data/out")
    ap.add_argument("--valid-frac", type=float, default=0.08)
    ap.add_argument("--holdout-per-family", type=int, default=2,
                    help="examples per family reserved for eval prompts (never trained)")
    ap.add_argument("--max-wild", type=int, default=0,
                    help="cap on wild-* examples so synthetic stays the style anchor (0 = no cap)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit",
                    help="tokenizer used for length stats")
    args = ap.parse_args()

    rows = []
    for path in args.inputs:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))

    skipped = [r for r in rows if not r["description"].strip()]
    rows = [r for r in rows if r["description"].strip()]
    if skipped:
        print(f"WARNING: dropped {len(skipped)} rows with empty descriptions "
              f"(need back-captioning): {[r['id'] for r in skipped][:8]}...")

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    if args.max_wild:
        wild = [r for r in rows if r["family"].startswith("wild-")]
        if len(wild) > args.max_wild:
            keep = set(id(r) for r in wild[: args.max_wild])
            rows = [r for r in rows if not r["family"].startswith("wild-") or id(r) in keep]
            print(f"capped wild examples at {args.max_wild} (had {len(wild)})")
    n_wild = sum(r["family"].startswith("wild-") for r in rows)
    print(f"mix: {len(rows) - n_wild} synthetic / {n_wild} wild")

    # per-family holdout for eval (in-distribution but never seen in training)
    holdout, train_pool, taken = [], [], {}
    for r in rows:
        fam = r["family"]
        if taken.get(fam, 0) < args.holdout_per_family:
            holdout.append(r)
            taken[fam] = taken.get(fam, 0) + 1
        else:
            train_pool.append(r)

    n_valid = max(8, int(len(train_pool) * args.valid_frac))
    valid, train = train_pool[:n_valid], train_pool[n_valid:]

    def to_chat(r):
        system = SYSTEM_PLAIN if r["family"].startswith("wild-") else SYSTEM
        return {"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": r["description"]},
            {"role": "assistant", "content": r["code"]},
        ]}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in (("train", train), ("valid", valid)):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in chunk:
                f.write(json.dumps(to_chat(r)) + "\n")
    with (out / "holdout.jsonl").open("w") as f:
        for r in holdout:
            f.write(json.dumps(r) + "\n")

    print(f"train {len(train)} | valid {len(valid)} | holdout {len(holdout)}")

    # token-length stats with the actual chat template (mask_prompt NaN gotcha)
    try:
        from mlx_lm import load
        _, tokenizer = load(args.model)
        lengths = []
        for r in train + valid:
            toks = tokenizer.apply_chat_template(to_chat(r)["messages"], tokenize=True,
                                                 add_generation_prompt=False)
            lengths.append(len(toks))
        lengths.sort()
        print(f"token lengths: min {lengths[0]}  p50 {lengths[len(lengths)//2]}  "
              f"p95 {lengths[int(len(lengths)*0.95)]}  max {lengths[-1]}")
        print(f"=> set max_seq_length > {lengths[-1]} in training/lora.yaml")
    except ImportError:
        print("mlx_lm not available in this interpreter; run with .venv/bin/python "
              "for token-length stats")


if __name__ == "__main__":
    main()
