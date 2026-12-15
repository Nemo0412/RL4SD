#!/usr/bin/env python3
"""Generate publication-quality figures of learned speculative tree patterns and joint RL policies."""

import argparse
import collections
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

ROOT = str(Path(__file__).resolve().parents[2])
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
PLOT_DATA_JSON = os.path.join(FIG_DIR, "plot_data.json")
os.makedirs(FIG_DIR, exist_ok=True)
BENCHES = ["mt_bench", "humaneval", "gsm8k"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_tree_topology(
    ax,
    x_center,
    y_root,
    dy,
    layer_verified,
    layer_unverified,
    color_main,
    color_light,
    width_scale=0.11,
    node_size=26,
    label_top=None,
    label_sub=None,
    max_draw_per_layer=13,
):
    """Draw a clean schematic speculative tree with verified (solid) vs candidate (hollow) nodes."""
    # Root node
    ax.scatter(
        [x_center], [y_root],
        s=node_size * 1.9, facecolor="#1F2937", edgecolor="#111827",
        linewidth=1.0, zorder=6
    )

    prev_xs = [x_center]
    prev_y = y_root

    for idx, (nv, nu) in enumerate(zip(layer_verified, layer_unverified)):
        y = y_root - (idx + 1) * dy
        n_tot = min(max_draw_per_layer, nv + nu)
        if n_tot <= 0:
            break
        # Proportional split of drawn nodes into verified (center) and unverified (flanks)
        if nv + nu > max_draw_per_layer:
            n_ver = max(1, int(round(max_draw_per_layer * nv / (nv + nu)))) if nv > 0 else 0
            n_unv = max_draw_per_layer - n_ver
        else:
            n_ver, n_unv = nv, nu

        span = (n_tot - 1) * width_scale
        xs = np.linspace(x_center - span / 2.0, x_center + span / 2.0, n_tot) if n_tot > 1 else np.array([x_center])

        # Center nodes are verified (highest cumulative score), flank nodes are unverified candidates
        left_u = n_unv // 2
        right_u = n_unv - left_u
        is_ver = [False] * left_u + [True] * n_ver + [False] * right_u

        # Draw edges from nearest parent in prev_xs
        for xi, ver in zip(xs, is_ver):
            px = min(prev_xs, key=lambda p: abs(p - xi))
            ax.plot(
                [px, xi], [prev_y, y],
                color=color_main if ver else "#CBD5E1",
                alpha=0.55 if ver else 0.50,
                linewidth=0.95 if ver else 0.65,
                zorder=2 if ver else 1,
            )

        # Draw unverified candidate nodes
        unv_xs = [xi for xi, ver in zip(xs, is_ver) if not ver]
        if unv_xs:
            ax.scatter(
                unv_xs, [y] * len(unv_xs),
                s=node_size * 0.72, facecolor="white", edgecolor="#94A3B8",
                linewidth=0.8, zorder=3
            )

        # Draw verified top-T nodes
        ver_xs = [xi for xi, ver in zip(xs, is_ver) if ver]
        if ver_xs:
            ax.scatter(
                ver_xs, [y] * len(ver_xs),
                s=node_size, facecolor=color_main, edgecolor="white",
                linewidth=0.55, zorder=5
            )
            # Soft verified-core envelope behind verified nodes
            if len(ver_xs) >= 2:
                pad = width_scale * 0.45
                rect = patches.FancyBboxPatch(
                    (min(ver_xs) - pad, y - dy * 0.28),
                    (max(ver_xs) - min(ver_xs)) + 2 * pad,
                    dy * 0.56,
                    boxstyle="round,pad=0.02,rounding_size=0.06",
                    facecolor=color_light, edgecolor="none", alpha=0.45, zorder=1.5
                )
                ax.add_patch(rect)

        # Next layer expands mostly from verified high-score parents
        prev_xs = ver_xs if ver_xs else list(xs)
        prev_y = y

    if label_top:
        ax.text(
            x_center, y_root + 1.02, label_top,
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111827"
        )
    if label_sub:
        ax.text(
            x_center, y_root + 0.26, label_sub,
            ha="center", va="bottom", fontsize=7.2, color="#4B5563", linespacing=1.18
        )


def plot_tree_patterns():
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 6.0), gridspec_kw={"wspace": 0.13})
    y_root = 10.65
    dy = 0.87

    panels = [
        {
            "title": "(a) Fixed EAGLE-3\n(Static Baseline)",
            "accent": "#475569",
            "light": "#E2E8F0",
            "badge": "d = 8 fixed  |  k = 10  |  T = 60",
            "footer": "Rigid uniform tree\nIgnores acceptance & draft cost",
            "trees": [
                {
                    "xc": 0.0,
                    "ver": [5, 5, 5, 4, 4, 3, 3, 2],
                    "unv": [2, 2, 2, 3, 3, 4, 4, 5],
                    "top": "100% of cycles",
                    "sub": "d=8, k=10/layer\nT=60 verified",
                    "ws": 0.17,
                    "ns": 30,
                }
            ],
        },
        {
            "title": "(b) DeepSeek-R1-8B\n(+15.4% vs EAGLE-3)",
            "accent": "#EA580C",
            "light": "#FFEDD5",
            "badge": "Mean d=1.19 | T=100 | Draft -65%",
            "footer": "Ultra-shallow stubby tree\nDraft 11.3 -> 3.9 ms, AL 2.24 -> 2.08",
            "trees": [
                {
                    "xc": -0.62,
                    "ver": [6],
                    "unv": [1],
                    "top": "80.6% cycles",
                    "sub": "d=1, k=[10,10]\nT=100 (or 50)",
                    "ws": 0.125,
                    "ns": 26,
                },
                {
                    "xc": 0.62,
                    "ver": [6, 11],
                    "unv": [1, 2],
                    "top": "19.4% cycles",
                    "sub": "d=2, k=[10,10,71]\nT=175 / 125",
                    "ws": 0.095,
                    "ns": 24,
                },
            ],
        },
        {
            "title": "(c) Vicuna-13B\n(+3.8% vs EAGLE-3)",
            "accent": "#2563EB",
            "light": "#DBEAFE",
            "badge": "Mean d=7.94 | T=150 | AL +14.7%",
            "footer": "Deep high-budget adaptive tree\n41% reach d=10 (>8), AL 7.39 -> 8.48",
            "trees": [
                {
                    "xc": -0.50,
                    "ver": [7, 8, 8, 7, 7, 6, 6, 5, 4, 4],
                    "unv": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                    "top": "74% (T=175)",
                    "sub": "d=5..10 dense\n2.9x verify",
                    "ws": 0.105,
                    "ns": 22,
                },
                {
                    "xc": 0.72,
                    "ver": [3, 3, 3, 3, 2, 2, 2, 2, 2, 1],
                    "unv": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                    "top": "20% (T=75)",
                    "sub": "d=10 slim spine\nhigh-confidence",
                    "ws": 0.105,
                    "ns": 22,
                },
            ],
        },
        {
            "title": "(d) Qwen3-8B + 0.6B*\n(+14.0%, heavy-draft contrast)",
            "accent": "#7C3AED",
            "light": "#EDE9FE",
            "badge": "Mean d=2.27 | T=91 | Draft -57%",
            "footer": "Short trunk + gated rare probe\nDraft 172.6 -> 73.9 ms, AL 7.75 -> 4.53",
            "trees": [
                {
                    "xc": -0.82,
                    "ver": [6],
                    "unv": [1],
                    "top": "55.8%",
                    "sub": "d=1\nT=100",
                    "ws": 0.092,
                    "ns": 23,
                },
                {
                    "xc": 0.05,
                    "ver": [4, 3, 5, 4],
                    "unv": [1, 1, 3, 3],
                    "top": "34.3%",
                    "sub": "d=2..4\nk=20 gate, T=75",
                    "ws": 0.090,
                    "ns": 21,
                },
                {
                    "xc": 0.90,
                    "ver": [2, 2, 2, 2, 2, 2, 2, 2, 1, 1],
                    "unv": [1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
                    "top": "3.9%",
                    "sub": "d=10\nT=75",
                    "ws": 0.086,
                    "ns": 19,
                },
            ],
        },
    ]

    for idx, (ax, p) in enumerate(zip(axes, panels)):
        ax.set_xlim(-1.44, 1.44)
        ax.set_ylim(0.15, 12.65)
        ax.axis("off")

        # Subtle panel frame
        frame = patches.FancyBboxPatch(
            (-1.39, 0.25), 2.78, 12.25,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#FAFBFC", edgecolor="#E2E8F0", linewidth=1.0, zorder=0
        )
        ax.add_patch(frame)

        # Depth ticks on left of each panel
        for d in range(1, 11):
            yd = y_root - d * dy
            ax.plot([-1.33, 1.33], [yd, yd], color="#E5E7EB", linewidth=0.5, zorder=0.5)
            if idx == 0:
                ax.text(-1.37, yd, f"d={d}", ha="right", va="center", fontsize=7.6, color="#6B7280")
            elif d in (1, 2, 5, 8, 10):
                ax.text(-1.31, yd + 0.14, f"d{d}", ha="left", va="bottom", fontsize=6.8, color="#9CA3AF")

        # EAGLE-3 depth=8 reference line
        y_d8 = y_root - 8 * dy
        ax.plot([-1.34, 1.34], [y_d8, y_d8], color="#475569", linestyle="--", linewidth=1.1, alpha=0.85, zorder=4)
        if idx == 0:
            ax.text(1.30, y_d8 + 0.14, "EAGLE-3 cap", ha="right", va="bottom", fontsize=7.0, color="#475569", fontweight="bold")

        # Draw sub-trees
        for t in p["trees"]:
            draw_tree_topology(
                ax,
                x_center=t["xc"],
                y_root=y_root,
                dy=dy,
                layer_verified=t["ver"],
                layer_unverified=t["unv"],
                color_main=p["accent"],
                color_light=p["light"],
                width_scale=t["ws"],
                node_size=t["ns"],
                label_top=t["top"],
                label_sub=t["sub"],
            )

        # Panel title
        ax.set_title(p["title"], pad=8, color="#111827")

        # Bottom summary strip inside panel
        strip = patches.FancyBboxPatch(
            (-1.30, 0.40), 2.60, 1.18,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="white", edgecolor=p["accent"], linewidth=0.9, alpha=0.96, zorder=6
        )
        ax.add_patch(strip)
        ax.text(0.0, 1.26, p["badge"], ha="center", va="center", fontsize=7.1, fontweight="bold", color=p["accent"], zorder=7)
        ax.text(0.0, 0.72, p["footer"], ha="center", va="center", fontsize=7.0, color="#374151", zorder=7)

    # Shared legend at top
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Root token", markerfacecolor="#1F2937", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Verified top-T draft tokens (sent to target)", markerfacecolor="#2563EB", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Unverified candidate pool (pruned before verify)", markerfacecolor="white", markeredgecolor="#94A3B8", markeredgewidth=1.1, markersize=6.5),
        Line2D([0], [0], color="#475569", linestyle="--", linewidth=1.2, label="Fixed EAGLE-3 depth cap (d=8)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=4,
        frameon=False, bbox_to_anchor=(0.5, 1.005), fontsize=8.4, columnspacing=1.5
    )

    fig.suptitle(
        "Learned Speculative Tree Patterns (T=0, aggregated across MT-Bench, HumanEval, GSM8K)",
        y=1.055, fontsize=12.2, fontweight="bold", color="#111827"
    )
    fig.text(
        0.5, -0.01,
        "*Qwen3-8B+0.6B is an earlier standalone-drafter contrast run (included to show the heavy-draft cost regime); panels (b)-(c) are EAGLE-3 models.",
        ha="center", va="top", fontsize=7.8, color="#6B7280"
    )

    out_png = os.path.join(FIG_DIR, "learned_tree_patterns.png")
    out_pdf = os.path.join(FIG_DIR, "learned_tree_patterns.pdf")
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("Saved:", out_png, out_pdf)


def plot_policy_heatmaps(use_json=False):
    models = [
        ("dsr1_8b", "DeepSeek-R1-8B\n(+15.4% vs EAGLE-3)", "Oranges", "#EA580C"),
        ("vicuna13b", "Vicuna-13B\n(+3.8% vs EAGLE-3)", "Blues", "#2563EB"),
        ("q8_06b", "Qwen3-8B + 0.6B*\n(+14.0%, standalone)", "Purples", "#7C3AED"),
        ("q32b", "Qwen3-32B\n(0.0% contrast)", "Greens", "#15803D"),
    ]
    size_bins = [25, 50, 60, 75, 100, 125, 150, 175]
    depths = list(range(1, 11))
    cached_json = json.load(open(PLOT_DATA_JSON)) if (use_json or not os.path.exists(os.path.join(RES_DIR, BENCHES[0], "dsr1_8b_policy_t0.jsonl"))) else None

    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.35), sharey=True, gridspec_kw={"wspace": 0.14})

    for idx, (m, title, cmap_name, accent) in enumerate(models):
        ax = axes[idx]
        if cached_json is not None:
            md = cached_json["models"][m]["methods"]["policy"]
            json_bins = cached_json["meta"]["size_bins"]
            col_idxs = [json_bins.index(s) for s in size_bins]
            pct = np.array([[md["joint_depth_size_pct"][r][c] for c in col_idxs] for r in range(len(depths))], dtype=float)
            bench_d = {b: md["per_bench"][b]["mean_depth"] for b in BENCHES}
        else:
            mat = np.zeros((len(depths), len(size_bins)), dtype=float)
            bench_d = {}
            total = 0
            for b in BENCHES:
                bd = []
                for line in open(os.path.join(RES_DIR, b, f"{m}_policy_t0.jsonl")):
                    c = json.loads(line)["choices"][0]
                    ds = c["dyn_depths"]
                    ts = c["dyn_tokens"]
                    bd.extend(ds)
                    for d, t in zip(ds, ts):
                        t_bin = 100 if t == 110 else t
                        if 1 <= d <= 10 and t_bin in size_bins:
                            mat[d - 1, size_bins.index(t_bin)] += 1
                        total += 1
                bench_d[b] = float(np.mean(bd))
            pct = 100.0 * mat / max(1, total)

        vmax = max(25.0, float(pct.max()))
        im = ax.imshow(pct, origin="lower", aspect="auto", cmap=cmap_name, vmin=0, vmax=vmax)

        # Cell annotations >= 1.5%
        for r in range(len(depths)):
            for c_idx in range(len(size_bins)):
                v = pct[r, c_idx]
                if v >= 1.5:
                    txt_color = "white" if v > vmax * 0.55 else "#111827"
                    ax.text(
                        c_idx, r, f"{v:.0f}%" if v >= 10 else f"{v:.1f}",
                        ha="center", va="center", fontsize=7.0,
                        fontweight="bold" if v >= 10 else "normal", color=txt_color
                    )

        # Mark Fixed EAGLE-3 (d=8 -> r=7, T=60 -> c=2)
        e_r = depths.index(8)
        e_c = size_bins.index(60)
        rect = patches.Rectangle(
            (e_c - 0.5, e_r - 0.5), 1.0, 1.0,
            fill=False, edgecolor="#111827", linewidth=1.6, linestyle="--", zorder=5
        )
        ax.add_patch(rect)
        ax.scatter([e_c], [e_r], marker="*", s=72, facecolor="#FACC15", edgecolor="#111827", linewidth=0.8, zorder=6)

        ax.set_xticks(range(len(size_bins)))
        ax.set_xticklabels([str(s) for s in size_bins], rotation=40, ha="right")
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels([f"d={d}" for d in depths])
        ax.set_xlabel("Verify budget T (tokens)")
        if idx == 0:
            ax.set_ylabel("Draft depth (cnet_step)")
        ax.set_title(title, pad=8, color="#111827")

        # Per-benchmark mean depth badge
        sub = f"Mean d: MT {bench_d['mt_bench']:.1f} | HE {bench_d['humaneval']:.1f} | GSM {bench_d['gsm8k']:.1f}"
        ax.text(
            0.5, -0.24, sub, transform=ax.transAxes,
            ha="center", va="top", fontsize=7.4, color=accent, fontweight="bold"
        )

        # Subtle gridlines between cells
        ax.set_xticks(np.arange(-0.5, len(size_bins), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(depths), 1), minor=True)
        ax.grid(which="minor", color="#E5E7EB", linestyle="-", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    star_handle = Line2D(
        [0], [0], marker="*", color="w", label="Fixed EAGLE-3 baseline (d=8, T=60)",
        markerfacecolor="#FACC15", markeredgecolor="#111827", markersize=10
    )
    fig.legend(handles=[star_handle], loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.035), fontsize=8.8)
    fig.suptitle(
        "Empirical Joint RL Policy Distribution P(depth d, verify budget T) across 3 Benchmarks (T=0)",
        y=1.095, fontsize=11.8, fontweight="bold", color="#111827"
    )

    out_png = os.path.join(FIG_DIR, "learned_policy_heatmaps.png")
    out_pdf = os.path.join(FIG_DIR, "learned_policy_heatmaps.pdf")
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("Saved:", out_png, out_pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-json", action="store_true", help="Read aggregated figures/plot_data.json instead of raw results/ JSONLs")
    args = parser.parse_args()
    plot_tree_patterns()
    plot_policy_heatmaps(use_json=args.from_json)
