#!/usr/bin/env python3
"""Small-tree schematic: what Fixed EAGLE-3, DDD and Ours can change from one decode cycle to the next.

Each policy is shown on two decode cycles (A, B). Drawn trees are scaled down: each row shows the tokens
expanded at that level, about one dot per 17 tokens (k=10 -> 2 dots, k=70 -> 4, k=90 -> 5, k=100 -> 6);
the real width k is written next to the row.
  - Fixed EAGLE-3: its configuration (depth 8, k=10, verify 60) every cycle.
  - DDD: its rule (k=10, verify 60; may stop before steps 5/7/9 when the beam's probability drops), illustrative cycles.
  - Ours: two concrete (depth, per-level k, T) patterns logged for Qwen3-32B + EAGLE-3 in figures/plot_data.json.

    python scripts/hpc/plot_policy_schematic.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures" / "plot_data.json"
OUT = ROOT / "figures" / "tree_policy_schematic"
INK, INK2, GRID = "#191919", "#666666", "#e5e7eb"
GRAY, ORANGE, BLUE = "#6b7280", "#f47230", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def dots(k):
    return max(2, round(k / 17))


def find(pats, depth, ks_tail, T):
    for p in pats:
        if p["depth"] == depth and p["layer_ks"][2:] == ks_tail and p["verify_tokens"] == T:
            return p
    raise SystemExit(f"pattern d={depth} k={ks_tail} T={T} not in plot_data.json")


def tree(ax, cx, ks, T, color, title, sub, max_level=8, w=0.36):
    """ks[j-1] = tokens expanded at level j (j = 1..depth); the level after the last holds leaves."""
    depth = len(ks)
    ax.scatter(cx, 0, s=110, color=INK, zorder=5)
    prev = [cx]
    for lvl in range(1, depth + 2):
        y = -lvl
        n = dots(ks[lvl - 1]) if lvl <= depth else 2 * len(prev)
        half = w * min(1.0, n / 6)
        xs = [cx] if n == 1 else [cx - half + 2 * half * i / (n - 1) for i in range(n)]
        for i, x in enumerate(xs):
            px = prev[min(len(prev) - 1, i * len(prev) // n)]
            ax.plot([px, x], [y + 1, y], color=color, lw=1.4 if lvl <= depth else 0.8,
                    alpha=0.9 if lvl <= depth else 0.35, zorder=2)
        if lvl <= depth:
            ax.scatter(xs, [y] * n, s=80, color=color, ec="white", lw=1.2, zorder=4)
            ax.text(cx + w + 0.05, y, f"k={ks[lvl - 1]}", va="center", fontsize=10, color=INK,
                    weight="bold" if ks[lvl - 1] != 10 else "normal")
        else:
            ax.scatter(xs, [y] * n, s=22, facecolor="white", ec=color, lw=1.0, zorder=4)
        prev = xs
    ax.text(cx, 1.05, title, ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(cx, 0.6, sub, ha="center", fontsize=9, color=INK2)
    ax.text(cx, -max_level - 1.9, f"verify T = {T}", ha="center", fontsize=11, color=INK, weight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1.4))


def panel(ax, name, color, desc, cycles, max_level=8):
    ax.set_xlim(-0.05, 2.35)
    ax.set_ylim(-max_level - 2.6, 1.9)
    ax.axis("off")
    for l in range(1, max_level + 2):
        ax.axhline(-l, xmin=0.02, xmax=0.98, color=GRID, lw=0.6, zorder=0)
    ax.text(0.0, 2.15, name, fontsize=17, weight="bold", color=color, va="bottom")
    ax.text(0.0, 1.75, desc, fontsize=10.5, color=INK2, va="bottom")
    for cx, (ks, T, t, s) in zip((0.5, 1.6), cycles):
        tree(ax, cx, ks, T, color, t, s, max_level)


def main():
    m = json.load(open(DATA))["models"]["q32b"]["methods"]["policy"]["top_patterns"]
    a = find(m, 2, [90], 50)                          # shallow cycle
    b = find(m, 6, [90, 100, 70, 70, 70], 125)       # deep cycle
    ours = [
        ([10] + a["layer_ks"][2:], a["verify_tokens"], "cycle A", f"logged pattern, {a['pct']:.1f}% of cycles"),
        ([10] + b["layer_ks"][2:], b["verify_tokens"], "cycle B", f"logged pattern, {b['pct']:.1f}% of cycles"),
    ]
    eagle = [([10] * 8, 60, "cycle A", "fixed config"), ([10] * 8, 60, "cycle B", "same tree")]
    ddd = [([10] * 4, 60, "cycle A", "beam prob. low → stop"), ([10] * 8, 60, "cycle B", "beam prob. high → go on")]

    fig = plt.figure(figsize=(19, 11.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[5.2, 1.15], hspace=0.08, wspace=0.06,
                          left=0.035, right=0.975, top=0.86, bottom=0.03)
    panel(fig.add_subplot(gs[0, 0]), "Fixed EAGLE-3", GRAY, "one hand-set tree, every cycle", eagle)
    panel(fig.add_subplot(gs[0, 1]), "DDD", ORANGE, "rule: cut the depth when the drafter is unsure", ddd)
    panel(fig.add_subplot(gs[0, 2]), "Ours (RL)", BLUE, "learned: depth, width per level and T per cycle", ours)

    # what each policy can change per cycle
    rows = [("depth", "✗  fixed at 8", "✓  rule: may stop before step 5 / 7 / 9", "✓  learned, 1–10"),
            ("width k per level", "✗  10 at every level", "✗  10 at every level", "✓  learned, 10–100 per level"),
            ("verify budget T", "✗  60", "✗  60", "✓  learned, 25–200")]
    for c, color in enumerate((GRAY, ORANGE, BLUE)):
        ax = fig.add_subplot(gs[1, c])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(plt.Rectangle((0.0, 0.02), 0.98, 0.96, fc="#f8fafc", ec=color, lw=1.4))
        for i, row in enumerate(rows):
            y = 0.78 - i * 0.3
            ok = row[c + 1].startswith("✓")
            ax.text(0.04, y, row[0], fontsize=11, color=INK2, va="center")
            ax.text(0.38, y, row[c + 1], fontsize=11, va="center", color=color if ok else INK2,
                    weight="bold" if ok else "normal")

    fig.text(0.035, 0.975, "How the three tree policies differ: what each one can change from one decode cycle to the next",
             fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.035, 0.935,
             "Schematic. Each row = tokens expanded at that tree level, drawn scaled down (one dot ≈ 17 tokens; the real width k is written next to it); "
             "hollow dots = leaves.\n"
             "Ours: two concrete patterns logged for Qwen3-32B + EAGLE-3 (T=0). EAGLE-3 / DDD: drawn from their rules "
             "(EAGLE-3: depth 8, k=10, T=60; DDD: same tree, stops early when the top-k beam probability drops).",
             fontsize=10.5, color=INK2, va="top")
    fig.savefig(OUT.with_suffix(".png"), dpi=180)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
