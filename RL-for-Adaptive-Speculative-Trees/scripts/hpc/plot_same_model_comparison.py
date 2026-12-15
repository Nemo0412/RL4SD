#!/usr/bin/env python3
"""Apples-to-apples same-(target, draft) speculative tree & policy comparison:
Fixed EAGLE-3 vs. Ours (Joint MAPPO) on DeepSeek-R1-8B and Vicuna-13B.
"""

import argparse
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
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_curves(model_key, mode, use_json=False):
    """Return (draft_reach[1..10], accept_reach[1..10], mean_al, mean_draft_ms, mean_cycle_ms)."""
    first_fp = os.path.join(RES_DIR, BENCHES[0], f"{model_key}_{mode}_t0.jsonl")
    if use_json or not os.path.exists(first_fp):
        data = json.load(open(PLOT_DATA_JSON))
        m = data["models"][model_key]["methods"][mode]
        return (
            m["draft_reach_1_to_10"],
            m["accept_reach_1_to_10"],
            m["avg_al"],
            m["avg_draft_ms"],
            m["avg_cycle_ms"],
        )

    ds, pns, dts = [], [], []
    tot_tok, tot_wt, tot_cyc = 0, 0.0, 0
    for b in BENCHES:
        fp = os.path.join(RES_DIR, b, f"{model_key}_{mode}_t0.jsonl")
        for line in open(fp):
            c = json.loads(line)["choices"][0]
            ds.extend(c.get("dyn_depths", []))
            pns.extend(c.get("pre_num", []))
            dts.extend(c.get("dtimes", []))
            tot_tok += sum(c["new_tokens"])
            tot_wt += sum(c["wall_time"])
            tot_cyc += sum(c["idxs"])
    darr = np.array(ds, dtype=float)
    parr = np.array(pns, dtype=float)
    # Layer d (cnet_step = d) generates draft token at position d+1 (after prefix layer 1),
    # which is accepted iff pre_num >= d + 2 (1 bonus token + prefix token + d EA-step tokens).
    draft_reach = [100.0 * float(np.mean(darr >= d)) for d in range(1, 11)]
    accept_reach = [100.0 * float(np.mean(parr >= d + 2)) for d in range(1, 11)]
    return (
        draft_reach,
        accept_reach,
        tot_tok / tot_cyc,
        1000.0 * float(np.mean(dts)) if dts else 0.0,
        1000.0 * tot_wt / tot_cyc,
    )


def draw_tree(
    ax,
    x_center,
    y_root,
    dy,
    layer_ver,
    layer_unv,
    color_main,
    color_light,
    wasted_from_layer=None,
    width_scale=0.14,
    node_size=26,
    label_top=None,
    label_sub=None,
):
    ax.scatter(
        [x_center], [y_root],
        s=node_size * 1.9, facecolor="#1F2937", edgecolor="#111827",
        linewidth=1.0, zorder=6
    )
    prev_xs = [x_center]
    prev_y = y_root

    for idx, (nv, nu) in enumerate(zip(layer_ver, layer_unv)):
        d = idx + 1
        y = y_root - d * dy
        n_tot = nv + nu
        if n_tot <= 0:
            break
        span = (n_tot - 1) * width_scale
        xs = np.linspace(x_center - span / 2.0, x_center + span / 2.0, n_tot) if n_tot > 1 else np.array([x_center])
        left_u = nu // 2
        right_u = nu - left_u
        is_ver = [False] * left_u + [True] * nv + [False] * right_u

        is_wasted = (wasted_from_layer is not None) and (d >= wasted_from_layer)
        c_node = "#DC2626" if is_wasted else color_main
        c_bg = "#FEE2E2" if is_wasted else color_light
        alpha_node = 0.35 if is_wasted else 1.0

        for xi, ver in zip(xs, is_ver):
            px = min(prev_xs, key=lambda p: abs(p - xi))
            ax.plot(
                [px, xi], [prev_y, y],
                color=c_node if ver else "#CBD5E1",
                alpha=(0.28 if is_wasted else 0.55) if ver else 0.40,
                linewidth=0.9 if ver else 0.6,
                zorder=2 if ver else 1,
            )

        unv_xs = [xi for xi, ver in zip(xs, is_ver) if not ver]
        if unv_xs:
            ax.scatter(
                unv_xs, [y] * len(unv_xs),
                s=node_size * 0.68, facecolor="white", edgecolor="#94A3B8",
                alpha=0.55 if is_wasted else 0.9, linewidth=0.75, zorder=3
            )

        ver_xs = [xi for xi, ver in zip(xs, is_ver) if ver]
        if ver_xs:
            ax.scatter(
                ver_xs, [y] * len(ver_xs),
                s=node_size, facecolor=c_node, edgecolor="white",
                alpha=alpha_node, linewidth=0.55, zorder=5
            )
            if len(ver_xs) >= 2:
                pad = width_scale * 0.45
                rect = patches.FancyBboxPatch(
                    (min(ver_xs) - pad, y - dy * 0.27),
                    (max(ver_xs) - min(ver_xs)) + 2 * pad,
                    dy * 0.54,
                    boxstyle="round,pad=0.02,rounding_size=0.06",
                    facecolor=c_bg, edgecolor="none",
                    alpha=0.45 if is_wasted else 0.50, zorder=1.5
                )
                ax.add_patch(rect)

        prev_xs = ver_xs if ver_xs else list(xs)
        prev_y = y

    if label_top:
        ax.text(
            x_center, y_root + 0.96, label_top,
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111827"
        )
    if label_sub:
        ax.text(
            x_center, y_root + 0.24, label_sub,
            ha="center", va="bottom", fontsize=7.2, color="#4B5563", linespacing=1.18
        )


def setup_tree_panel(ax, title, accent, badge, footer, show_depth_labels=True, d8_note=None):
    y_root = 10.65
    dy = 0.87
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(0.15, 12.55)
    ax.axis("off")

    frame = patches.FancyBboxPatch(
        (-1.38, 0.25), 2.76, 12.15,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#FAFBFC", edgecolor="#E2E8F0", linewidth=1.0, zorder=0
    )
    ax.add_patch(frame)

    for d in range(1, 11):
        yd = y_root - d * dy
        ax.plot([-1.32, 1.32], [yd, yd], color="#E5E7EB", linewidth=0.5, zorder=0.5)
        if show_depth_labels:
            ax.text(-1.36, yd, f"d={d}", ha="right", va="center", fontsize=7.6, color="#6B7280")
        elif d in (1, 2, 5, 8, 10):
            ax.text(-1.30, yd + 0.13, f"d{d}", ha="left", va="bottom", fontsize=6.7, color="#9CA3AF")

    y_d8 = y_root - 8 * dy
    ax.plot([-1.33, 1.33], [y_d8, y_d8], color="#475569", linestyle="--", linewidth=1.1, alpha=0.85, zorder=4)
    if d8_note:
        ax.text(1.29, y_d8 - 0.16, d8_note, ha="right", va="top", fontsize=7.0, fontweight="bold", color="#B91C1C")

    ax.set_title(title, pad=6, color="#111827")

    strip = patches.FancyBboxPatch(
        (-1.29, 0.38), 2.58, 1.15,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="white", edgecolor=accent, linewidth=0.95, alpha=0.96, zorder=6
    )
    ax.add_patch(strip)
    ax.text(0.0, 1.21, badge, ha="center", va="center", fontsize=7.2, fontweight="bold", color=accent, zorder=7)
    ax.text(0.0, 0.69, footer, ha="center", va="center", fontsize=7.0, color="#374151", zorder=7)
    return y_root, dy


def plot_survival(ax, d_e, a_e, d_p, a_p, accent, title, highlight_mode):
    xs = np.arange(1, 11)
    # Fixed EAGLE-3 drafted & accepted
    ax.step(xs, d_e, where="mid", color="#64748B", linestyle="--", linewidth=1.6, label="EAGLE-3 drafted")
    ax.plot(xs, a_e, color="#475569", marker="s", markersize=4.5, linewidth=1.7, label="EAGLE-3 accepted")

    # Ours drafted & accepted
    ax.step(xs, d_p, where="mid", color=accent, linestyle=":", linewidth=2.0, label="Ours (MAPPO) drafted")
    ax.plot(xs, a_p, color=accent, marker="o", markersize=5.2, linewidth=2.2, label="Ours (MAPPO) accepted")

    if highlight_mode == "waste":
        # Shade wasted draft compute in EAGLE-3 (d=3..8)
        mask = xs >= 3
        ax.fill_between(
            xs[mask], np.array(a_e)[mask], np.array(d_e)[mask],
            step="mid", color="#FCA5A5", alpha=0.35, label="Wasted EAGLE-3 draft (cut by RL)"
        )
        ax.annotate(
            "6 wasted layers\ncut by RL\n(Draft -65%)",
            xy=(5.5, 58), xytext=(4.3, 66),
            fontsize=7.6, fontweight="bold", color="#B91C1C",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9),
        )
        ax.annotate(
            "Higher d1 usage\n(33.5% -> 37.3%)",
            xy=(1.0, a_p[0]), xytext=(2.8, 36),
            fontsize=7.2, fontweight="bold", color=accent,
            arrowprops=dict(arrowstyle="->", color=accent, lw=1.0),
        )
    else:
        # Shade unlocked accepted gain past d=8 and across layers
        ax.fill_between(
            xs, a_e, a_p, where=(np.array(a_p) >= np.array(a_e)),
            interpolate=True, color="#93C5FD", alpha=0.40, label="Extra accepted depth unlocked"
        )
        ax.axvline(8.0, color="#475569", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.annotate(
            "47.3% hit d=8\nceiling!",
            xy=(8.0, a_e[7]), xytext=(5.2, 34),
            fontsize=7.3, fontweight="bold", color="#B91C1C",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        )
        ax.annotate(
            "33.3% reach\nd=10!",
            xy=(10.0, a_p[9]), xytext=(7.2, 12),
            fontsize=7.3, fontweight="bold", color="#1D4ED8",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
        )

    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(-3, 108)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"d{d}" for d in xs])
    ax.set_xlabel("Draft layer d (cnet_step)")
    ax.set_ylabel("Decode cycles (%)")
    ax.set_title(title, pad=6, color="#111827")
    ax.grid(True, linestyle="-", color="#E5E7EB", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right" if highlight_mode == "waste" else "lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E5E7EB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-json", action="store_true", help="Read aggregated figures/plot_data.json instead of raw results/ JSONLs")
    args = parser.parse_args()

    ds_de, ds_ae, _, ds_edms, _ = load_curves("dsr1_8b", "eagle3", use_json=args.from_json)
    ds_dp, ds_ap, _, ds_pdms, _ = load_curves("dsr1_8b", "policy", use_json=args.from_json)
    vc_de, vc_ae, _, vc_edms, _ = load_curves("vicuna13b", "eagle3", use_json=args.from_json)
    vc_dp, vc_ap, _, vc_pdms, _ = load_curves("vicuna13b", "policy", use_json=args.from_json)

    fig, axes = plt.subplots(
        2, 3, figsize=(15.0, 11.4),
        gridspec_kw={"width_ratios": [1.0, 1.15, 1.32], "wspace": 0.20, "hspace": 0.44}
    )
    fig.subplots_adjust(top=0.87, bottom=0.06, left=0.05, right=0.98)

    # ================= ROW 1: DeepSeek-R1-Distill-Llama-8B + EAGLE-3 =================
    y_root, dy = setup_tree_panel(
        axes[0, 0],
        title="Fixed EAGLE-3 (1.36x)",
        accent="#475569",
        badge="d=8 fixed | k=10 | T=60",
        footer=f"Draft {ds_edms:.1f} ms | AL 2.24 | d3..d8 <8% used",
        show_depth_labels=True,
    )
    draw_tree(
        axes[0, 0], 0.0, y_root, dy,
        layer_ver=[5, 5, 4, 4, 3, 3, 2, 2],
        layer_unv=[2, 2, 3, 3, 4, 4, 5, 5],
        color_main="#475569", color_light="#E2E8F0",
        wasted_from_layer=3, width_scale=0.16, node_size=26,
        label_top="100% static tree",
        label_sub="Layers d3..d8 (red)\nmostly wasted",
    )
    axes[0, 0].text(
        1.27, y_root - 5.5 * dy, "Wasted draft\n(d3..d8)",
        ha="right", va="center", fontsize=7.2, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8)
    )

    y_root, dy = setup_tree_panel(
        axes[0, 1],
        title="Ours: Joint MAPPO (1.57x, +15.4%)",
        accent="#EA580C",
        badge="Mean d=1.19 | T=100 | Draft -65%",
        footer=f"Draft {ds_pdms:.1f} ms | AL 2.08 | 0% reach d>=3",
        show_depth_labels=False,
    )
    draw_tree(
        axes[0, 1], -0.62, y_root, dy,
        layer_ver=[6], layer_unv=[1],
        color_main="#EA580C", color_light="#FFEDD5",
        width_scale=0.125, node_size=26,
        label_top="80.6% cycles",
        label_sub="d=1, k=[10,10]\nT=100 (or 50)",
    )
    draw_tree(
        axes[0, 1], 0.62, y_root, dy,
        layer_ver=[6, 11], layer_unv=[1, 2],
        color_main="#EA580C", color_light="#FFEDD5",
        width_scale=0.095, node_size=24,
        label_top="19.4% cycles",
        label_sub="d=2, k=[10,10,71]\nT=175 / 125",
    )

    plot_survival(
        axes[0, 2], ds_de, ds_ae, ds_dp, ds_ap,
        accent="#EA580C",
        title="Drafted vs. Accepted Depth (Same Model)",
        highlight_mode="waste",
    )

    # ================= ROW 2: Vicuna-13B + EAGLE-3 =================
    y_root, dy = setup_tree_panel(
        axes[1, 0],
        title="Fixed EAGLE-3 (4.43x)",
        accent="#475569",
        badge="d=8 fixed | k=10 | T=60",
        footer=f"Draft {vc_edms:.1f} ms | AL 7.39 | 47.3% hit cap",
        show_depth_labels=True,
        d8_note="47.3% truncated at d=8!",
    )
    draw_tree(
        axes[1, 0], 0.0, y_root, dy,
        layer_ver=[5, 5, 5, 4, 4, 3, 3, 2],
        layer_unv=[2, 2, 2, 3, 3, 4, 4, 5],
        color_main="#475569", color_light="#E2E8F0",
        width_scale=0.16, node_size=26,
        label_top="100% static tree",
        label_sub="Capped at d=8, T=60\nleaves AL on table",
    )

    y_root, dy = setup_tree_panel(
        axes[1, 1],
        title="Ours: Joint MAPPO (4.60x, +3.8%)",
        accent="#2563EB",
        badge="Mean d=7.94 | T=150 | AL +14.7%",
        footer=f"Draft {vc_pdms:.1f} ms | AL 8.48 | 41% reach d=10",
        show_depth_labels=False,
    )
    draw_tree(
        axes[1, 1], -0.50, y_root, dy,
        layer_ver=[7, 8, 8, 7, 7, 6, 6, 5, 4, 4],
        layer_unv=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        color_main="#2563EB", color_light="#DBEAFE",
        width_scale=0.105, node_size=22,
        label_top="74% (T=175)",
        label_sub="d=5..10 dense\n2.9x verify budget",
    )
    draw_tree(
        axes[1, 1], 0.72, y_root, dy,
        layer_ver=[3, 3, 3, 3, 2, 2, 2, 2, 2, 1],
        layer_unv=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        color_main="#2563EB", color_light="#DBEAFE",
        width_scale=0.105, node_size=22,
        label_top="20% (T=75)",
        label_sub="d=10 slim spine\nhigh-confidence",
    )

    plot_survival(
        axes[1, 2], vc_de, vc_ae, vc_dp, vc_ap,
        accent="#2563EB",
        title="Drafted vs. Accepted Depth (Same Model)",
        highlight_mode="unlock",
    )

    # Row group headers positioned dynamically above each row's axes
    row1_top = axes[0, 0].get_position().y1
    row2_top = axes[1, 0].get_position().y1
    fig.text(
        0.045, row1_top + 0.038,
        "Row 1 — Same Target & Draft: DeepSeek-R1-Distill-Llama-8B + EAGLE-3  (Low-Acceptance Regime: RL Cuts Wasted Deep Layers)",
        fontsize=10.4, fontweight="bold", color="#9A3412"
    )
    fig.text(
        0.045, row2_top + 0.038,
        "Row 2 — Same Target & Draft: Vicuna-13B + EAGLE-3  (High-Acceptance Regime: RL Breaks d=8 Cap & Expands Verify Budget)",
        fontsize=10.4, fontweight="bold", color="#1E40AF"
    )

    # Top legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Root token", markerfacecolor="#1F2937", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Verified top-T tokens", markerfacecolor="#2563EB", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Wasted draft layers (used <8%)", markerfacecolor="#DC2626", alpha=0.45, markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Unverified candidate pool", markerfacecolor="white", markeredgecolor="#94A3B8", markeredgewidth=1.1, markersize=6.5),
        Line2D([0], [0], color="#475569", linestyle="--", linewidth=1.2, label="EAGLE-3 cap (d=8)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=5,
        frameon=False, bbox_to_anchor=(0.51, 0.962), fontsize=8.4, columnspacing=1.2
    )
    fig.suptitle(
        "Same-(Target, Draft) Tree Pattern Comparison: Fixed EAGLE-3 vs. Learned RL Policy (T=0, 3 Benchmarks)",
        y=0.992, fontsize=12.4, fontweight="bold", color="#111827"
    )

    out_png = os.path.join(FIG_DIR, "same_model_tree_comparison.png")
    out_pdf = os.path.join(FIG_DIR, "same_model_tree_comparison.pdf")
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("Saved:", out_png, out_pdf)


if __name__ == "__main__":
    main()
