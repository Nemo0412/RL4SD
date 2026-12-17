#!/usr/bin/env python3
"""Easier-to-read 2-D version of the policy visualisation (reads figures/policy3d_data_<tag>.json).

Row 1: heat-maps of the expected width K(d, c) for EAGLE-3 | DDD | Ours (0 = already stopped).
Row 2: (a-c) width-vs-depth profile at low / medium / high draft confidence, (d) realised depth vs confidence.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
NAMES = {"q14b": "Qwen3-14B", "vicuna13b": "Vicuna-13B", "q32b": "Qwen3-32B", "dsr1_8b": "DeepSeek-R1-8B"}
COL = dict(eagle3="#7f7f7f", ddd="#1f77b4", ours="#d62728")
LAB = dict(eagle3="EAGLE-3 (fixed depth 8, width 10)", ddd="DDD (width 10, early-stop rule)", ours="Ours (learned)")


def main(tag):
    d = json.load(open(FIG / f"policy3d_data_{tag}.json"))
    cs, ds, lens = np.array(d["cs"]), np.array(d["ds"]), np.array(d["lens"])
    ours = np.nan_to_num(np.array(d["width_ours"], dtype=float)) * np.array(d["reach_ours"])  # unreached = already stopped = 0
    W = dict(eagle3=np.array(d["width_eagle3"]), ddd=np.array(d["width_ddd"]), ours=ours)       # [depth, conf]
    D = {m: np.array(d[f"depth_{m}"]) for m in COL}                                               # [len, conf]
    li = int(np.argmin(abs(lens - d["seq_len_fixed"])))

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.15, 1], hspace=0.38, wspace=1.6)
    # ---------------- row 1: heat-maps
    ysel = list(range(0, len(cs), 2))
    for p, m in enumerate(("eagle3", "ddd", "ours")):
        ax = fig.add_subplot(gs[0, p * 4:(p + 1) * 4])
        im = ax.imshow(W[m][:, ysel].T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100,
                       extent=[-0.5, len(ds) - 0.5, -0.5, len(ysel) - 0.5])
        ax.set_yticks(range(len(ysel))); ax.set_yticklabels([f"{cs[j]:.2f}" for j in ysel], fontsize=8)
        ax.set_xticks(ds)
        for yi, j in enumerate(ysel):
            for x in ds:
                v = W[m][x, j]
                ax.text(x, yi, f"{v:.0f}", ha="center", va="center", fontsize=7, color="w" if v < 55 else "k")
        ax.set_xlabel("depth $d$ of the current layer"); ax.set_ylabel("draft confidence $c$ (high = easy text)")
        ax.set_title(LAB[m], color=COL[m], fontweight="bold", fontsize=11)
    cax = fig.add_axes([0.915, 0.58, 0.01, 0.3]); fig.colorbar(im, cax=cax, label="width K (mean; 0 = stopped)")

    # ---------------- row 2: width profiles at three confidence levels
    levels = [("low confidence (c≈0.35)", 0.35), ("medium (c≈0.65)", 0.65), ("high (c≈0.90)", 0.90)]
    for p, (title, c) in enumerate(levels):
        ax = fig.add_subplot(gs[1, p * 3:(p + 1) * 3]); j = int(np.argmin(abs(cs - c)))
        for m in ("eagle3", "ddd", "ours"):
            ax.plot(ds, W[m][:, j], "-o", color=COL[m], lw=2.2 if m == "ours" else 1.6, ms=4, label=LAB[m].split(" (")[0])
        ax.set_title(title, fontsize=11); ax.set_xlabel("depth $d$"); ax.set_ylim(-3, 103); ax.grid(alpha=.3)
        if p == 0: ax.set_ylabel("width K at depth d"); ax.legend(fontsize=8, loc="upper right")
    # depth vs confidence
    ax = fig.add_subplot(gs[1, 9:12])
    ax.plot(cs, D["eagle3"][li], color=COL["eagle3"], lw=1.8, label="EAGLE-3")
    ax.plot(cs, D["ddd"][li], color=COL["ddd"], lw=1.8, label="DDD")
    ax.plot(cs, D["ours"][li], color=COL["ours"], lw=2.4, label=f"Ours (ℓ={lens[li]})")
    ax.fill_between(cs, D["ours"].min(0), D["ours"].max(0), color=COL["ours"], alpha=.18, label=f"Ours, ℓ∈[{lens[0]},{lens[-1]}]")
    ax.set_xlabel("draft confidence $c$"); ax.set_ylabel("realised tree depth"); ax.set_ylim(0, 10.5); ax.grid(alpha=.3)
    ax.set_title("depth (when to stop)", fontsize=11); ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{NAMES[tag]}: what each policy does — width per layer (top, bottom-left) and stopping depth (bottom-right)\n"
                 f"(synthetic draft layers, ℓ={d['seq_len_fixed']}; average of random drafts; ckpt {d['ckpt']} step {d['step']})", fontsize=12, y=0.99)
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"policy_{tag}_summary2d.{e}", dpi=160, bbox_inches="tight")
    print("saved", FIG / f"policy_{tag}_summary2d.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="q14b")
    main(ap.parse_args().tag)
