"""Render-verify candidate examples: keep only code that actually produces an MP4.

The only ground truth in this project. Every candidate — synthetic template
output, harvested wild code, or model generation at eval time — passes through
the same gate: render with `manim -ql` in a sandbox dir, demand exit code 0 and
a non-trivial MP4 on disk.

Zero dependencies beyond the stdlib + the `manim` CLI on PATH.

Usage:
    python3 data/verify.py --in data/out/candidates.jsonl --out data/out/verified.jsonl
"""

import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SCENE_RE = re.compile(r"class\s+(\w+)\s*\(\s*\w*Scene\w*\s*[,)]")


def scene_name(code):
    m = SCENE_RE.search(code)
    return m.group(1) if m else None


def render_one(row, timeout=300):
    """Returns (id, ok, error_tail)."""
    code = row["code"]
    scene = scene_name(code)
    if scene is None:
        return row["id"], False, "no Scene subclass found"
    with tempfile.TemporaryDirectory(prefix="scenesmith-") as td:
        tdp = Path(td)
        (tdp / "scene.py").write_text(code)
        try:
            proc = subprocess.run(
                ["manim", "render", "-ql", "--disable_caching",
                 "--media_dir", str(tdp / "media"), "scene.py", scene],
                cwd=tdp, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return row["id"], False, "render timeout"
        except FileNotFoundError:
            return row["id"], False, "manim CLI not on PATH"
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-10:]
            return row["id"], False, "\n".join(tail)
        mp4s = list((tdp / "media").rglob("*.mp4"))
        if not mp4s:
            return row["id"], False, "exit 0 but no mp4 produced"
        if max(p.stat().st_size for p in mp4s) < 5000:
            return row["id"], False, "mp4 suspiciously small"
    return row["id"], True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--failures", default=None,
                    help="where to write failing rows + errors (default: <out>.failures)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.inp).read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in rows}
    failures_path = Path(args.failures or args.out + ".failures")

    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_one, r, args.timeout): r["id"] for r in rows}
        done = 0
        for fut in as_completed(futs):
            rid, ok, err = fut.result()
            results[rid] = (ok, err)
            done += 1
            if done % 25 == 0 or done == len(rows):
                passed = sum(1 for ok_, _ in results.values() if ok_)
                print(f"[{done}/{len(rows)}] pass so far: {passed}", flush=True)

    passed = [by_id[rid] for rid, (ok, _) in results.items() if ok]
    failed = [{**by_id[rid], "error": err} for rid, (ok, err) in results.items() if not ok]
    # keep original candidate order
    passed.sort(key=lambda r: r["id"])

    with open(args.out, "w") as f:
        for r in passed:
            f.write(json.dumps(r) + "\n")
    with open(failures_path, "w") as f:
        for r in failed:
            f.write(json.dumps(r) + "\n")

    fam_total = Counter(r.get("family", "?") for r in rows)
    fam_pass = Counter(r.get("family", "?") for r in passed)
    print(f"\nverified {len(passed)}/{len(rows)} "
          f"({100 * len(passed) / max(len(rows), 1):.1f}%) -> {args.out}")
    for fam in sorted(fam_total):
        print(f"  {fam:10s} {fam_pass[fam]:3d}/{fam_total[fam]:3d}")
    if failed:
        print(f"failures with error tails -> {failures_path}")


if __name__ == "__main__":
    main()
