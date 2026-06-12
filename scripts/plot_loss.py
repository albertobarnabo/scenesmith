"""Parse mlx-lm training logs into loss.csv + a publishable loss.svg.

Zero dependencies. Handles resumed runs: when the reported iteration number
resets (a --resume-adapter-file restart logs iters from 1 again), subsequent
iterations are offset by the running maximum so the curve stays monotonic.

    python3 scripts/plot_loss.py training/train.log --out-dir training
"""

import argparse
import re
from pathlib import Path

TRAIN_RE = re.compile(r"Iter (\d+): Train loss ([\d.]+)")
VAL_RE = re.compile(r"Iter (\d+): Val loss ([\d.]+)")


def parse(paths):
    train, val = [], []
    offset, last = 0, 0
    for path in paths:
        for line in Path(path).read_text(errors="ignore").splitlines():
            m = TRAIN_RE.search(line) or VAL_RE.search(line)
            if not m:
                continue
            n = int(m.group(1))
            if n + offset < last - 5:   # iteration counter reset -> resumed run
                offset = last
            it = n + offset
            last = max(last, it)
            (train if "Train loss" in line else val).append((it, float(m.group(2))))
    return sorted(set(train)), sorted(set(val))


def svg_plot(train, val, width=820, height=420):
    pad = 56
    pts = train + val
    xmax = max(p[0] for p in pts)
    ymax = max(p[1] for p in pts)
    ymin = min(p[1] for p in pts)
    yspan = (ymax - ymin) or 1.0

    def sx(x):
        return pad + (width - 2 * pad) * x / xmax

    def sy(y):
        return height - pad - (height - 2 * pad) * (y - ymin) / yspan

    def poly(series):
        return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in series)

    grid, labels = [], []
    for i in range(5):
        y = ymin + yspan * i / 4
        gy = sy(y)
        grid.append(f'<line x1="{pad}" y1="{gy:.1f}" x2="{width - pad}" y2="{gy:.1f}" '
                    f'stroke="#21262d" stroke-width="1"/>')
        labels.append(f'<text x="{pad - 8}" y="{gy + 4:.1f}" text-anchor="end" '
                      f'fill="#8b949e" font-size="12">{y:.2f}</text>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        x = xmax * frac
        gx = sx(x)
        labels.append(f'<text x="{gx:.1f}" y="{height - pad + 18}" text-anchor="middle" '
                      f'fill="#8b949e" font-size="12">{int(x)}</text>')

    val_dots = "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="#d29922"/>'
                       for x, y in val)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
     viewBox="0 0 {width} {height}" font-family="Menlo, monospace">
  <rect width="{width}" height="{height}" fill="#0e1116"/>
  {"".join(grid)}
  {"".join(labels)}
  <polyline points="{poly(train)}" fill="none" stroke="#58a6ff" stroke-width="2"/>
  <polyline points="{poly(val)}" fill="none" stroke="#d29922" stroke-width="2" stroke-dasharray="5,4"/>
  {val_dots}
  <text x="{pad}" y="28" fill="#e6edf3" font-size="15">Scenesmith LoRA — loss</text>
  <text x="{width - pad}" y="28" text-anchor="end" fill="#58a6ff" font-size="13">train</text>
  <text x="{width - pad - 60}" y="28" text-anchor="end" fill="#d29922" font-size="13">val</text>
  <text x="{(width) / 2}" y="{height - 14}" text-anchor="middle" fill="#8b949e" font-size="12">iteration</text>
</svg>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out-dir", default="training")
    args = ap.parse_args()

    train, val = parse(args.logs)
    out = Path(args.out_dir)
    with (out / "loss.csv").open("w") as f:
        f.write("iter,series,loss\n")
        for it, loss in train:
            f.write(f"{it},train,{loss}\n")
        for it, loss in val:
            f.write(f"{it},val,{loss}\n")
    (out / "loss.svg").write_text(svg_plot(train, val))
    print(f"{len(train)} train pts, {len(val)} val pts -> {out}/loss.csv, {out}/loss.svg")
    if val:
        print(f"latest val loss: {val[-1][1]:.3f} @ iter {val[-1][0]}")


if __name__ == "__main__":
    main()
