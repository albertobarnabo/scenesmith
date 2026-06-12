"""Merge back-captions into a verified JSONL.

captions file format: one JSON object per line, {"id": ..., "description": ...}.
Rows whose id appears in the captions file get their description replaced;
rows with empty descriptions and no caption are dropped (can't train on them).

    python3 data/apply_captions.py --verified data/out/verified_wild.jsonl \
        --captions data/out/captions_docs.jsonl
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", required=True)
    ap.add_argument("--captions", required=True)
    args = ap.parse_args()

    captions = {}
    for line in Path(args.captions).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            captions[r["id"]] = r["description"].strip()

    rows = [json.loads(l) for l in Path(args.verified).read_text().splitlines() if l.strip()]
    out, dropped, applied = [], 0, 0
    for r in rows:
        if r["id"] in captions:
            r["description"] = captions[r["id"]]
            applied += 1
        if not r["description"].strip():
            dropped += 1
            continue
        out.append(r)

    Path(args.verified).write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"applied {applied} captions, dropped {dropped} caption-less rows, "
          f"{len(out)} rows remain in {args.verified}")


if __name__ == "__main__":
    main()
