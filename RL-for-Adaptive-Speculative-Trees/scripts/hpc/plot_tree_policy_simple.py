#!/usr/bin/env python3
"""Readable tree-pattern comparison: Fixed EAGLE-3 vs DDD vs Ours on one (target, draft) pair.

Top row: the most common draft tree of each policy, drawn as nodes and edges on one depth scale.
  - small light dots: every candidate token the drafter produced at that level
  - large dark dots : the k tokens that were expanded (each gets k children on the next level)
  Level 1 -> level 2 links are exact (each of the 10 first-level tokens gets 10 children). Deeper down,
  which 10 of the 100 candidates are expanded changes every cycle, so their positions are illustrative.
Bottom row: how deep each policy drafts and how many tokens it sends to the target, per decode cycle.
That is where the adaptivity of the learned policy shows: it picks a different tree each cycle.

    python scripts/hpc/plot_tree_policy_simple.py [--model dsr1_8b]
"""
import argparse
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures" / "plot_data.json"
OUT = ROOT / "figures" / "tree_policy_comparison"

INK, INK2, GRID = "#191919", "#666666", "#e5e7eb"
POLICIES = [  # key, name, color, one-line description
    ("eagle3", "Fixed EAGLE-3", "#6b7280", "same tree every cycle"),
    ("ddd", "DDD", "#f47230", "rule: stop early when confidence drops"),
    ("policy", "Ours (RL)", "#257de0", "learned: picks depth, width and budget per cycle"),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#9ca3af"})


def main_pattern(m):
    """Most common (depth, layer_ks) structure, its share of cycles and its most common T."""
    g = collections.defaultdict(lambda: [0.0, collections.Counter()])
    for p in m["top_patterns"]:
        k = (p["depth"], tuple(p["layer_ks"]))
        g[k][0] += p["pct"]
        g[k][1][p["verify_tokens"]] += p["pct"]
    (d, ks), (pct, ts) = max(g.items(), key=lambda kv: kv[1][0])
    return d, list(ks), pct, ts.most_common(1)[0][0]


def alt_expansion(m, d):
    """Width the policy picks when it goes one step deeper than its main tree: (level, [(k, pct of cycles)], reach %)."""
    e = m.get("layer_ks", {}).get(f"L{d + 1}")
    if not e or e["reach_pct"] < 2 or e["reach_pct"] > 99.5:
        return None
    ch = [(k, e["reach_pct"] * p / 100) for k, p in e["top"] if p >= 5]
    return d + 1, ch, e["reach_pct"]


def draw_tree(ax, depth, ks, color, max_level, alt=None):
    """Levels 1..depth+1. Level 1 = ks[0] tokens under the root; step j expands ks[j] tokens, each with ks[j] children."""
    width = 100.0
    rows = [ks[0]] + [k * k for k in ks[1:depth + 1]]       # candidates per level
    expand = [ks[j + 1] for j in range(depth)] + [0]        # expanded per level (last level: none)
    ax.scatter([0], [0], s=170, color=INK, zorder=5)

    prev_parents = [(0.0, 0.0)]
    for lvl, (n, k) in enumerate(zip(rows, expand), start=1):
        y = -lvl
        xs = np.linspace(-width / 2, width / 2, n) if n > 1 else np.array([0.0])
        n_par = len(prev_parents)
        per = n // n_par  # children per parent
        for i, (px, py) in enumerate(prev_parents):  # edges: parent -> its children block
            kids = xs[i * per:(i + 1) * per]
            for cx in kids[:: max(1, len(kids) // 10)]:
                ax.plot([px, cx], [py, y], color=color, lw=0.6, alpha=0.35, zorder=1)
        ax.scatter(xs, [y] * n, s=10 if n > 20 else 40, color=color, alpha=0.45, lw=0, zorder=2)
        if k:
            if lvl == 1:
                sel = np.arange(n)
            else:  # illustrative: spread the expanded tokens over the candidate blocks
                sel = np.linspace(0, n - 1, k).round().astype(int)
            ax.scatter(xs[sel], [y] * len(sel), s=46, color=color, ec="white", lw=0.8, zorder=4)
            prev_parents = [(xs[i], y) for i in sel]
        label = f"{n} tokens" + (f", {k} expanded" if k else "")
        if alt and lvl == alt[0]:
            label += "\n(others leaf)"
        ax.text(width / 2 + 6, y, label, va="center", fontsize=9, color=INK2)

    if alt:  # cycles that go one level deeper: the learned width there, drawn faded
        lvl, choices, reach = alt
        y = -lvl
        n = rows[lvl - 1]
        xs = np.linspace(-width / 2, width / 2, n)
        kmax = max(k for k, _ in choices)
        sel = np.linspace(0, n - 1, min(kmax, n)).round().astype(int)
        ax.scatter(xs[sel], [y] * len(sel), s=34, facecolor="none", ec=color, lw=1.0, zorder=5)
        ys = y - 1
        xs2 = np.linspace(-width / 2, width / 2, 100)
        for i in sel[::5]:
            for cx in xs2[max(0, int(i) - 3):int(i) + 4:3]:
                ax.plot([xs[i], cx], [y, ys], color=color, lw=0.6, alpha=0.25, ls=(0, (2, 2)), zorder=1)
        ax.scatter(xs2, [ys] * 100, s=8, color=color, alpha=0.25, lw=0, zorder=2)
        ks_txt = " or ".join(str(k) for k, _ in sorted(choices))
        ax.text(-width / 2, ys - 0.6,
                f"{reach:.0f}% of cycles go one level deeper and\nwiden level 2: expand {ks_txt} tokens\n(EAGLE-3 / DDD: always 10)",
                ha="left", va="top", fontsize=10, color=color, weight="bold")
        ax.text(width / 2 + 6, ys, f"{min(k * k for k, _ in choices):,}–{kmax * kmax:,} tokens", va="center", fontsize=9, color=INK2)

    ax.set_xlim(-width / 2 - 4, width / 2 + 42)
    ax.set_ylim(-max_level - 2.1, 0.6)
    ax.set_yticks([-l for l in range(1, max_level + 1)])
    ax.set_yticklabels([f"level {l}" for l in range(1, max_level + 1)], fontsize=9, color=INK2)
    ax.set_xticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    for l in range(1, max_level + 1):
        ax.axhline(-l, color=GRID, lw=0.6, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dsr1_8b")
    a = ap.parse_args()
    model = json.load(open(DATA))["models"][a.model]
    pols = [p for p in POLICIES if p[0] in model["methods"]]

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(2, len(pols), height_ratios=[2.2, 1], hspace=0.22, wspace=0.18,
                          left=0.06, right=0.955, top=0.84, bottom=0.07)
    max_level = 9

    for c, (key, name, color, desc) in enumerate(pols):
        m = model["methods"][key]
        d, ks, pct, T = main_pattern(m)
        ax = fig.add_subplot(gs[0, c])
        draw_tree(ax, d, ks, color, max_level, alt=alt_expansion(m, d) if pct <= 99.5 else None)
        if c:
            ax.set_yticklabels([])
        ax.set_title(f"{name}\n", fontsize=15, weight="bold", color=color, loc="left", pad=6)
        ax.text(0, 1.02, desc, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")
        n_tok = sum([ks[0]] + [k * k for k in ks[1:d + 1]])
        share = "every cycle" if pct > 99.5 else f"its most common tree ({pct:.0f}% of cycles)"
        note = (f"{share}\n{d} draft step{'s' if d > 1 else ''}  ·  {n_tok} candidate tokens  ·  "
                f"top {T} sent to the target")
        if pct <= 99.5:  # summarise the other trees this policy picks
            rest = [p for p in m["top_patterns"] if (p["depth"], p["layer_ks"]) != (d, ks)]
            if rest:
                share = 100.0 - pct  # top_patterns lists only the 8 most common, so take the complement
                ds = sorted({p["depth"] for p in rest})
                kk = sorted({p["layer_ks"][-1] for p in rest})
                ts = sorted({p["verify_tokens"] for p in rest})
                rng = lambda v: str(v[0]) if len(v) == 1 else f"{v[0]}–{v[-1]}"
                note += (f"\nother {share:.0f}%: {rng(ds)} draft steps, wider ({rng(kk)} expanded), "
                         f"top {rng(ts)} sent")
        if m.get("benches") and len(m["benches"]) < 3:
            note += "\n(MT-Bench only)"
        ax.text(-50, -max_level - 1.0, note, fontsize=10.5, color=INK, va="top",
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=color, lw=1.2))

    # bottom left: depth chosen per cycle
    axd = fig.add_subplot(gs[1, 0])
    depths = np.arange(1, 11)
    bw = 0.8 / len(pols)
    for i, (key, name, color, _) in enumerate(pols):
        v = np.array(model["methods"][key]["depth_dist_1_to_10"])
        axd.bar(depths + (i - (len(pols) - 1) / 2) * bw, v, width=bw * 0.92, color=color, label=name, zorder=3)
        for x, y in zip(depths, v):
            if y >= 5:
                axd.text(x + (i - (len(pols) - 1) / 2) * bw, y + 2, f"{y:.0f}%", ha="center", fontsize=8.5, color=INK)
    axd.set_xticks(depths)
    axd.set_xticklabels([str(x) for x in depths])
    axd.set_xlabel("draft steps in the tree (depth)", fontsize=10.5, color=INK2)
    axd.set_ylabel("% of decode cycles", fontsize=10.5, color=INK2)
    axd.set_ylim(0, 128)
    axd.set_yticks(range(0, 101, 20))
    axd.set_title("How deep does each policy draft?", fontsize=13, weight="bold", color=INK, loc="left")
    axd.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.66, 1.0))
    axd.set_xlim(0.4, 8.6)
    axd.set_xticks(range(1, 9))
    axd.set_xticklabels([str(x) for x in range(1, 9)])

    # bottom middle: width = tokens expanded at each level
    axw = fig.add_subplot(gs[1, 1])
    for i, (key, name, color, _) in enumerate(pols):
        lk = model["methods"][key].get("layer_ks", {})
        off = (i - (len(pols) - 1) / 2) * 0.18
        line_x, line_y = [], []
        for lvl in range(1, 9):
            e = lk.get(f"L{lvl}")
            if not e or e["reach_pct"] < 1:
                continue
            for k, p in e["top"]:
                share = e["reach_pct"] * p / 100  # % of all cycles that expand k tokens at this level
                if share < 1:
                    continue
                axw.scatter(lvl + off, k, s=min(30 + 1.0 * share, 110), color=color, ec="white", lw=0.8, zorder=4)
                if key == "policy" and share < 99.5:
                    axw.annotate(f"{share:.0f}% of cycles", (lvl + off, k), xytext=(10, 0),
                                 textcoords="offset points", va="center", fontsize=8.5, color=INK)
            if e["top"][0][1] > 99:
                line_x.append(lvl + off); line_y.append(e["top"][0][0])
        axw.plot(line_x, line_y, color=color, lw=1.6, zorder=3)
    axw.set_xlim(0.4, 8.6)
    axw.set_xticks(range(1, 9))
    axw.set_ylim(0, 115)
    axw.set_xlabel("tree level", fontsize=10.5, color=INK2)
    axw.set_ylabel("tokens expanded (width k)", fontsize=10.5, color=INK2)
    axw.set_title("How wide does each policy expand?", fontsize=13, weight="bold", color=INK, loc="left")
    axw.text(0.98, 0.97, "level-1 width is fixed at 10 for all policies;\nOurs learns the width from level 2 on\n(dot size ~ share of cycles)",
             transform=axw.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)

    # bottom right: tokens sent to the target (T)
    axt = fig.add_subplot(gs[1, len(pols) - 1])
    bins = model and json.load(open(DATA))["meta"]["size_bins"]
    rows = []
    for key, name, color, _ in pols:
        m = model["methods"][key]
        dist = dict(zip(bins, m["size_dist"]))
        if sum(dist.values()) < 1:  # fixed budget, not binned (T = 59)
            dist = {60: 100.0}
        rows.append((name, color, dist))
    used = sorted({b for _, _, dd in rows for b, v in dd.items() if v >= 1})
    yb = np.arange(len(used))
    hb = 0.8 / len(rows)
    for i, (name, color, dd) in enumerate(rows):
        axt.barh(yb + (i - (len(rows) - 1) / 2) * hb, [dd.get(b, 0) for b in used], height=hb * 0.92,
                 color=color, zorder=3)
    axt.set_yticks(yb)
    axt.set_yticklabels([("≈60" if b == 60 else str(b)) for b in used])
    axt.invert_yaxis()
    axt.set_xlabel("% of decode cycles", fontsize=10.5, color=INK2)
    axt.set_ylabel("tokens sent to target (T)", fontsize=10.5, color=INK2)
    axt.set_title("How many tokens are verified?", fontsize=13, weight="bold", color=INK, loc="left")

    for ax in (axd, axw, axt):
        ax.grid(axis="x" if ax is axt else "y", color=GRID, lw=0.7, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9.5)

    fig.suptitle(f"Draft-tree shape: {model['display_name']} + EAGLE-3 drafter (same model, only the tree policy differs)",
                 fontsize=16, weight="bold", color=INK, x=0.06, ha="left", y=0.975)
    fig.text(0.06, 0.93,
             "Small dots = candidate tokens drafted at that level; big dots = tokens expanded to the next level. "
             "\nEAGLE-3 is deep and narrow, DDD cuts it at depth 4, Ours stays shallow, widens level 2 when it goes deeper, and verifies more tokens.\n"
             "Which deeper tokens get expanded changes every cycle, so their positions are illustrative; all counts are from the eval logs (T=0).",
             fontsize=10, color=INK2, va="top")
    fig.savefig(OUT.with_suffix(".png"), dpi=180)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
