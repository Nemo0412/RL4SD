#!/usr/bin/env python3
"""Same (target, draft) pair, different tree policies: Fixed EAGLE-3 vs DDD vs LtD vs RADAR vs Ours.

One row per model with a clear speedup gain. Every tree is drawn from the logged
(depth, layer_ks, verify_tokens) patterns in figures/plot_data.json, with no schematic widths:

  level 1     : the root's top-10 draft tokens               (layer_ks[0] = 10 candidates)
  step j      : top-k_j parents (by cumulative score) of level j are expanded,
                each gets k_j children -> level j+1 has k_j^2 candidates
  verify      : top-T candidates over all levels are sent to the target

Within a level, filled dots / bars = expanded parents (k_j), light band = candidate pool
(width ~ log10 #candidates). Which T of the candidates are verified at each level
is not logged, so it is given as the "verify T of N" ratio under each tree.

A method shows up as soon as models[key]["methods"][name] exists with "top_patterns"
(export_plot_data.py already emits "ddd"; add "ltd" / "radar" there once those evals land).
Missing methods are drawn as an explicit "no results yet" slot, never invented.

Usage: python plot_policy_vs_baselines.py [--models dsr1_8b q8_06b]
"""
import argparse
import collections
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures" / "plot_data.json"
OUT = ROOT / "figures" / "policy_vs_baselines_trees"

INK, INK2, GRID = "#191919", "#666666", "#e5e7eb"
METHODS = [  # (key in plot_data, label, color)
    ("eagle3", "Fixed EAGLE-3", "#6b7280"),
    ("ddd", "DDD", "#f47230"),
    ("ltd", "LtD", "#00b894"),
    ("radar", "RADAR", "#f2a600"),
    ("policy", "Ours (MAPPO)", "#257de0"),
]
MAX_LEVEL = 11  # depth 10 -> 11 token levels


def group_patterns(method, n_show):
    """Group concrete patterns by tree structure (depth, layer_ks); T becomes a mix."""
    g = collections.OrderedDict()
    for p in method.get("top_patterns", []):
        key = (p["depth"], tuple(p["layer_ks"]))
        e = g.setdefault(key, {"depth": p["depth"], "ks": list(p["layer_ks"]), "pct": 0.0, "T": []})
        e["pct"] += p["pct"]
        e["T"].append((p["verify_tokens"], p["pct"]))
    groups = [e for e in sorted(g.values(), key=lambda e: -e["pct"]) if e["pct"] >= 1.0][:n_show]
    return groups


def modal_deep_pattern(method, depth):
    """Modal per-layer width for cycles that reach `depth` (labelled as modal, not a concrete pattern)."""
    lk = method.get("layer_ks", {})
    ks = []
    for i in range(depth + 1):
        e = lk.get(f"L{i}")
        if not e:
            return None
        ks.append(e["top"][0][0])
    pct = method["depth_dist_1_to_10"][depth - 1]
    return {"depth": depth, "ks": ks, "pct": pct, "T": [], "modal": True}


def level_counts(ks):
    n = [ks[0]]
    for k in ks[1:]:
        n.append(k * k)
    return n


def half_w(n, w):
    return w / 2 * min(1.0, 0.12 + 0.88 * math.log10(max(n, 2)) / 4.0)


def draw_tree(ax, cx, w, pat, color, y_top=0.0, dy=1.0):
    ks = pat["ks"]
    depth = pat["depth"]
    ns = level_counts(ks)
    ys = [y_top - dy * (l + 1) for l in range(len(ns))]
    root = (cx, y_top)

    def parent_xs(level):  # expanded parents at this level (k = ks[level+1])
        k, n, h = ks[level + 1], ns[level], half_w(ns[level], w)
        span = h * (0.9 if k >= n else min(0.9, 0.35 + 0.55 * k / n))
        if k == 1:
            return [cx], span
        return [cx - span + 2 * span * i / (k - 1) for i in range(k)], span

    # root -> level-1 candidates
    h1 = half_w(ns[0], w)
    for i in range(ns[0]):
        x = cx - h1 * 0.9 + 1.8 * h1 * i / max(ns[0] - 1, 1)
        ax.plot([root[0], x], [root[1], ys[0]], color=color, lw=0.8, alpha=0.55, zorder=2)

    for l, (n, y) in enumerate(zip(ns, ys)):
        h = half_w(n, w)
        ax.add_patch(FancyBboxPatch((cx - h, y - 0.2), 2 * h, 0.4,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=color, ec="none", alpha=0.13, zorder=1))
        if l < depth:  # expanded level: draw parents + fans to the children band
            k = ks[l + 1]
            xs, span = parent_xs(l)
            hn = half_w(ns[l + 1], w)
            for i, x in enumerate(xs):
                a, b = cx - hn + 2 * hn * i / k, cx - hn + 2 * hn * (i + 1) / k
                ax.add_patch(Polygon([(x, y - 0.12), (a, ys[l + 1] + 0.2), (b, ys[l + 1] + 0.2)],
                                     closed=True, fc=color, ec="none",
                                     alpha=0.22 if k <= 20 else 0.08, zorder=2))
            if k <= 20:
                ax.scatter(xs, [y] * len(xs), s=16, color=color, ec="white", lw=0.6, zorder=4)
            else:
                ax.add_patch(FancyBboxPatch((cx - span, y - 0.09), 2 * span, 0.18,
                                            boxstyle="round,pad=0,rounding_size=0.09",
                                            fc=color, ec="none", zorder=4))
            lab = f"{n:,}→k={k}"
        else:  # leaf level: candidates only
            m = min(n, 24)
            xs = [cx - h * 0.92 + 1.84 * h * i / max(m - 1, 1) for i in range(m)]
            ax.scatter(xs, [y] * m, s=5, color=color, alpha=0.55, lw=0, zorder=3)
            lab = f"{n:,}"
        ax.text(cx + w / 2 + 0.03, y, lab, fontsize=6.3, color=INK2, va="center", ha="left")
    ax.scatter([root[0]], [root[1]], s=46, color=INK, zorder=5)


def t_text(pat):
    if pat.get("modal"):
        return "modal k per layer"
    tot = sum(p for _, p in pat["T"])
    mix = sorted(pat["T"], key=lambda t: -t[1])
    return "T=" + "/".join(str(t) for t, _ in mix[:3]) + (f" ({mix[0][1] / tot * 100:.0f}% T={mix[0][0]})" if len(mix) > 1 else "")


def tree_panel(ax, method, color, title, n_show, extra=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(-MAX_LEVEL - 2.6, 1.4)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.005, -MAX_LEVEL - 2.5), 0.99, MAX_LEVEL + 3.75,
                                boxstyle="round,pad=0,rounding_size=0.02",
                                fc="#fafafa", ec="#d1d5db", lw=0.8, zorder=0))
    ax.text(0.5, 1.75, title, ha="center", va="bottom", fontsize=10.5, weight="bold", color=INK)
    for l in range(1, MAX_LEVEL + 1):
        ax.axhline(-l, color=GRID, lw=0.5, zorder=0)
    if method is None:
        ax.text(0.5, -MAX_LEVEL / 2, "no T=0 results\nin plot_data.json",
                ha="center", va="center", fontsize=8.5, color=INK2, style="italic")
        ax.add_patch(FancyBboxPatch((0.04, -MAX_LEVEL + 1), 0.92, MAX_LEVEL - 3, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="none", ec="#9ca3af", ls=(0, (4, 3)), lw=1.0, zorder=1))
        return
    pats = group_patterns(method, n_show)
    if extra:
        pats.append(extra)
    m = len(pats)
    cw = 0.84 / m
    for i, p in enumerate(pats):
        cx = 0.03 + cw * (i + 0.42)
        draw_tree(ax, cx, cw * 0.62, p, color)
        ax.text(cx, 1.05, f"{p['pct']:.1f}% of cycles", ha="center", fontsize=8.5, weight="bold", color=INK)
        N = sum(level_counts(p["ks"]))
        sub = f"d={p['depth']}"
        if p.get("modal"):
            sub += "\n" + t_text(p)
        else:
            Tmain = max(p["T"], key=lambda t: t[1])[0]
            sub += f", {t_text(p)}\nverify {min(Tmain, N)} of {N:,} cand."
        ax.text(cx, -MAX_LEVEL - 0.75, sub, ha="center", va="top", fontsize=7.2, color=INK2, linespacing=1.25)
    s = (f"mean d = {method['mean_depth']:.2f}  |  mean T = {method['mean_verify_tokens']:.0f}\n"
         f"accept length {method['avg_al']:.2f}  |  {method['n_cycles']:,} cycles")
    ax.text(0.5, -MAX_LEVEL - 2.15, s, ha="center", va="center", fontsize=8.2, color=INK, weight="bold")


def reach_panel(ax, model, methods):
    for key, label, color in methods:
        m = model["methods"].get(key)
        if m is None:
            continue
        lv = list(range(2, 12))
        ax.plot(lv, m["accept_reach_1_to_10"], color=color, lw=2, marker="o", ms=4, label=f"{label} accepted", zorder=3)
        ax.plot(lv, m["draft_reach_1_to_10"], color=color, lw=1.2, ls=(0, (2, 2)), label=f"{label} drafted", zorder=2)
    ax.set_xlim(1.6, 11.4)
    ax.set_ylim(-3, 105)
    ax.set_xticks(range(2, 12))
    ax.set_xlabel("token level (level ℓ = draft step ℓ−1)", fontsize=8.5, color=INK2)
    ax.set_ylabel("% of cycles reaching level", fontsize=8.5, color=INK2)
    ax.set_title("Drafted vs accepted depth", fontsize=10.5, weight="bold", color=INK, pad=14)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.legend(fontsize=7, frameon=False, loc="upper right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["dsr1_8b"])
    ap.add_argument("--methods", nargs="+", default=["eagle3", "ddd", "policy"],
                    help="columns, from: " + " ".join(k for k, _, _ in METHODS))
    args = ap.parse_args()
    methods = [m for m in METHODS if m[0] in args.methods]
    data = json.load(open(DATA))

    rows = len(args.models)
    # tree-panel width: the fixed tree needs ~1, a mixture policy ~3.4 for 4-5 patterns, missing ones 0.7
    def col_w(key):
        has = any(data["models"][mk]["methods"].get(key) for mk in args.models)
        if not has:
            return 0.7
        n = max(len(group_patterns(data["models"][mk]["methods"][key], 4)) for mk in args.models
                if data["models"][mk]["methods"].get(key))
        return 1.1 if key == "eagle3" else max(1.1, 0.75 * n + 0.4)
    widths = [col_w(k) for k, _, _ in methods] + [1.5]
    fig = plt.figure(figsize=(3.3 * sum(widths) + 2, 8.6 * rows + 1.6))
    gs = fig.add_gridspec(rows, len(methods) + 1, width_ratios=widths,
                          wspace=0.08, hspace=0.3, left=0.035, right=0.99, top=0.80 if rows == 1 else 0.86, bottom=0.06)
    for r, mk in enumerate(args.models):
        model = data["models"][mk]
        for c, (key, label, color) in enumerate(methods):
            ax = fig.add_subplot(gs[r, c])
            meth = model["methods"].get(key)
            title = label
            if meth is not None and meth.get("benches") and len(meth["benches"]) < 3:
                title += "  (" + "+".join({"mt_bench": "MT-Bench", "gsm8k": "GSM8K", "humaneval": "HumanEval"}.get(x, x)
                                          for x in meth["benches"]) + " only)"
            extra = None
            if key == "policy" and meth is not None and meth["depth_dist_1_to_10"][9] > 2:
                extra = modal_deep_pattern(meth, 10)
            tree_panel(ax, meth, color, title, n_show=1 if key == "eagle3" else 4, extra=extra)
            if c == 0:
                for l in range(1, MAX_LEVEL + 1):
                    ax.text(-0.01, -l, f"L{l}", ha="right", va="center", fontsize=7.5, color=INK2)
            if c == 0:
                row_top = ax.get_position().y1
        reach_panel(fig.add_subplot(gs[r, len(methods)]), model, methods)
        drafter = model["draft"].split("/")[-1]
        fig.text(0.035, row_top + 0.045 / rows,
                 f"{chr(65 + r)}.  Target {model['display_name'].split(' +')[0]}   ·   Draft {drafter}"
                 f"   ·   same target & drafter, only the tree policy differs",
                 fontsize=12.5, weight="bold", color=INK)
    fig.suptitle("Learned speculative-tree policy vs baselines on the same (target, draft) pair  "
                 "(T=0)", fontsize=15, weight="bold", color=INK, y=0.985)
    fig.text(0.5, 0.925 if rows == 1 else 0.962,
             "Each tree is a logged (depth, per-layer width k, verify budget T) pattern. Dots/solid bar = the k parents expanded at that level; "
             "light band = candidate pool (width ∝ log #cand.);\nright-hand numbers = #candidates → k expanded. "
             "% = share of decode cycles (patterns <1% omitted). Stats pooled over MT-Bench / HumanEval / GSM8K unless a panel says otherwise. "
             "Tree patterns only, no speedup comparison.",
             ha="center", fontsize=9, color=INK2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
