#!/usr/bin/env python3
"""Rank hyperparameter variants by validation tokens/s (checkpoints/hp2_<model>_<tag>_joint/val_summary.txt).
Reports step-0 (fixed EAGLE-3 tree, same prompts), best, and mean of the best 3 (robust to the 50-prompt val noise)."""
import glob, os, re, sys
from collections import defaultdict
root = os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints")
runs = defaultdict(dict)
for f in glob.glob(os.path.join(root, "hp2_*_joint", "val_summary.txt")):
    m = re.match(r"hp2_(.+?)_(e01_lr3|e01_big|e01_clip2|e01|e003|e0|[a-z0-9_]+)_joint", os.path.basename(os.path.dirname(f)))
    if not m: continue
    rows = [tuple(map(float, l.split())) for l in open(f) if l.strip()]
    steps = dict(rows)
    rl = sorted((v for s, v in rows if s > 0), reverse=True)
    if not rl: continue
    runs[m.group(1)][m.group(2)] = (steps.get(0.0), rl[0], sum(rl[:3]) / min(3, len(rl)), len(rl))
for model, d in runs.items():
    print(f"== {model} ==")
    base = next(iter(d.values()))[0]
    print(f"{'variant':<12}{'EAGLE-3(val)':>14}{'best':>9}{'top3-mean':>11}{'vs EAGLE-3':>12}{'#val':>6}")
    for tag, (b0, best, top3, n) in sorted(d.items(), key=lambda kv: -kv[1][2]):
        print(f"{tag:<12}{(b0 or base):>14.2f}{best:>9.2f}{top3:>11.2f}{100*(top3/(b0 or base)-1):>+11.1f}%{n:>6}")
