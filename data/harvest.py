"""Harvest wild Manim CE examples for the training mix.

Sources:
  docs   - `.. manim::` example blocks from a shallow clone of ManimCommunity/manim
           (docstrings + rst docs). CE-correct by construction, MIT.
  hf     - community datasets via the HF datasets-server REST API (no deps):
           SuienR/ManimBench-v1, bespokelabs/bespoke-manim,
           generaleoley/manim-codegen, thanhkt/manim_code

Static filters reject sure losers cheaply (ManimGL-isms, LaTeX — not installed
on this machine —, external assets, monsters). Everything that survives still
has to pass the render gate (data/verify.py); the filters here are only an
optimization to avoid wasting render time.

Usage:
    python3 data/harvest.py --out data/out/wild_candidates.jsonl
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
import textwrap
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"

# sure-loser markers: ManimGL API, LaTeX (not installed), external IO, interactivity
REJECT = [
    r"\bfrom manimlib\b", r"\bimport manimlib\b", r"\bShowCreation\b",
    r"\bTextMobject\b", r"\bTexMobject\b", r"\bTexText\b", r"\bCONFIG\s*=",
    r"\bMathTex\b", r"(?<![\w.])Tex\(", r"\bBraceLabel\b", r"\bBraceText\b",
    r"\bTitle\(", r"\bget_axis_labels\b", r"\bget_x_axis_label\b", r"\bget_y_axis_label\b",
    r"\bImageMobject\b", r"\bSVGMobject\b", r"\badd_sound\b", r"\bopen\(",
    r"\brequests\b", r"\burllib\b", r"\binput\(", r"\bembed\(",
    r"\bself\.interactive", r"\bVoiceoverScene\b", r"\bAzureService\b",
]
REJECT_RE = [re.compile(p) for p in REJECT]
SCENE_RE = re.compile(r"class\s+\w+\s*\(\s*\w*Scene\w*\s*[,)]")
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def strip_fences(text):
    m = FENCE_RE.findall(text or "")
    if m:
        return max(m, key=len).strip()
    return (text or "").strip()


def normalize(code):
    code = strip_fences(code)
    code = code.replace("\r\n", "\n").replace("\t", "    ")
    if "from manim import" not in code and "import manim" not in code:
        code = "from manim import *\n\n" + code
    return code.strip() + "\n"


def static_ok(code):
    if not (200 <= len(code) <= 6000):
        return False
    if not SCENE_RE.search(code):
        return False
    if any(rx.search(code) for rx in REJECT_RE):
        return False
    try:
        compile(code, "<wild>", "exec")
    except SyntaxError:
        return False
    return True


def fetch_rows(dataset, split, total, limit):
    """Page through the datasets-server API via curl (the python.org installer's
    urllib can't see macOS trust roots; curl can)."""
    rows = []
    offset = 0
    while offset < min(total, limit if limit else total):
        url = (f"{API}?dataset={urllib.request.quote(dataset, safe='')}"
               f"&config=default&split={split}&offset={offset}&length=100")
        proc = subprocess.run(["curl", "-sS", "--fail", "--max-time", "90", url],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  fetch failed at offset {offset} for {dataset}: {proc.stderr.strip()}")
            break
        payload = json.loads(proc.stdout)
        batch = [r["row"] for r in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def harvest_docs(tmp):
    """Extract `.. manim:: Name` example blocks from the CE repo.

    Line-based parser, NOT a multiline regex: nested quantifiers over 100KB
    source files backtrack catastrophically.
    """
    repo = tmp / "manim-repo"
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/ManimCommunity/manim", str(repo)],
                       check=True, capture_output=True, text=True)
    directive = re.compile(r"^[ \t]*\.\. manim:: (\w+)\s*$")
    out = []
    for path in list(repo.rglob("*.py")) + list((repo / "docs").rglob("*.rst")):
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        i = 0
        while i < len(lines):
            m = directive.match(lines[i])
            if not m:
                i += 1
                continue
            name = m.group(1)
            base_indent = len(lines[i]) - len(lines[i].lstrip())
            i += 1
            block = []
            while i < len(lines):
                ln = lines[i]
                if ln.strip():
                    indent = len(ln) - len(ln.lstrip())
                    if indent <= base_indent:
                        break
                block.append(ln)
                i += 1
            # drop leading blank/option lines (:hide_source: etc.)
            while block and (not block[0].strip() or block[0].strip().startswith(":")):
                block.pop(0)
            if block:
                out.append((name, textwrap.dedent("\n".join(block))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/out/wild_candidates.jsonl")
    ap.add_argument("--tmp", default="data/tmp")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    candidates, seen = [], set()
    stats = {}

    def add(source, desc, code):
        code = normalize(code)
        if not static_ok(code):
            return False
        key = hashlib.sha1(re.sub(r"\s+", "", code).encode()).hexdigest()
        if key in seen:
            return False
        seen.add(key)
        candidates.append({"id": f"{source}-{len(candidates):04d}",
                           "family": f"wild-{source}",
                           "description": (desc or "").strip(),
                           "code": code})
        return True

    # 1. official CE docs examples (no descriptions yet -> back-captioned later)
    docs = harvest_docs(tmp)
    kept = sum(add("docs", "", code) for _, code in docs)
    stats["docs"] = (kept, len(docs))

    # 2. ManimBench: curated, human-reviewed descriptions
    # (the "all" split 500s on the datasets-server; fetch train+test separately)
    rows = (fetch_rows("SuienR/ManimBench-v1", "train", 316, None)
            + fetch_rows("SuienR/ManimBench-v1", "test", 100, None))
    kept = sum(add("manimbench", r.get("Reviewed Description") or r.get("Generated Description"),
                   r.get("Code", "")) for r in rows)
    stats["manimbench"] = (kept, len(rows))

    # 3. bespoke-manim: Claude-3.7 math videos; mostly LaTeX, expect heavy cull
    rows = fetch_rows("bespokelabs/bespoke-manim", "train", 1000, None)
    kept = sum(add("bespoke", r.get("question", ""), r.get("python_code", "")) for r in rows)
    stats["bespoke"] = (kept, len(rows))

    # 4. manim-codegen: query -> answer (markdown-fenced code)
    rows = fetch_rows("generaleoley/manim-codegen", "train", 1622, None)
    kept = sum(add("codegen", r.get("query", ""), r.get("answer", "")) for r in rows)
    stats["codegen"] = (kept, len(rows))

    # 5. thanhkt/manim_code: large and noisy; sample to keep render budget sane
    rows = fetch_rows("thanhkt/manim_code", "train", 4400, 4400)
    rng.shuffle(rows)
    kept = 0
    for r in rows:
        if kept >= 700:
            break
        kept += add("thanhkt", r.get("input", ""), r.get("output", ""))
    stats["thanhkt"] = (kept, len(rows))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in candidates:
            f.write(json.dumps(r) + "\n")

    print(f"wrote {len(candidates)} wild candidates -> {out}")
    for src, (kept, total) in stats.items():
        print(f"  {src:11s} kept {kept:4d} / {total:4d} fetched")


if __name__ == "__main__":
    main()
