#!/usr/bin/env python3
"""3-D *scatter* version of the policy figures: one panel, the three policies overlaid in different colours.
Reads figures/policy3d_data_<tag>.json (made by plot_policy_3d.py).  Only needs numpy + matplotlib.
  width fig : x = depth d, y = draft confidence c, z = expected width K (0 = stopped)
  depth fig : x = sequence length l (log2), y = draft confidence c, z = realised depth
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
LAB = dict(eagle3="EAGLE-3 (fixed)", ddd="DDD (rule)", ours="Ours (learned)")
MK = dict(eagle3="s", ddd="^", ours="o")
SZ = dict(eagle3=28, ddd=34, ours=46)


def scatter3d(ax, X, Y, Z, m, dx=0.0, dy=0.0, stems=True):
    X, Y, Z = (np.asarray(a, float).ravel() for a in (X, Y, Z))
    if stems:
        for x, y, z in zip(X, Y, Z):
            ax.plot([x + dx, x + dx], [y + dy, y + dy], [0, z], color=COL[m], alpha=0.25, lw=0.6)
    ax.scatter(X + dx, Y + dy, Z, c=COL[m], marker=MK[m], s=SZ[m], alpha=0.9, edgecolors="k", linewidths=0.3,
               label=LAB[m], depthshade=True)


def main(tag, elev, azim):
    d = json.load(open(FIG / f"policy3d_data_{tag}.json"))
    cs, ds, lens = np.array(d["cs"]), np.array(d["ds"]), np.array(d["lens"])
    cs_sel = cs[::2]; cj = list(range(0, len(cs), 2))
    ours = np.nan_to_num(np.array(d["width_ours"], dtype=float)) * np.array(d["reach_ours"])
    W = dict(eagle3=np.array(d["width_eagle3"]), ddd=np.array(d["width_ddd"]), ours=ours)

    # ---------------------------------------------------------------- width
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    Xg, Yg = np.meshgrid(ds, cs_sel, indexing="ij")
    off = dict(eagle3=-0.045, ddd=0.0, ours=0.045)        # small y-dodge so equal points do not hide each other
    for m in ("eagle3", "ddd", "ours"):
        scatter3d(ax, Xg, Yg, W[m][:, cj], m, dy=off[m])
    ax.set_xlabel("depth $d$ of the current layer", labelpad=8); ax.set_ylabel("confidence $c$ (high = easy)", labelpad=8)
    ax.set_zlabel("width $K$  (0 = stopped)", labelpad=6)
    ax.set_xticks(ds); ax.set_zlim(0, 100); ax.view_init(elev, azim); ax.legend(loc="upper left", fontsize=10)
    ax.set_title(f"{NAMES[tag]}: tree width chosen at each depth / confidence\n(ℓ={d['seq_len_fixed']}, mean of random drafts)", fontsize=12)
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"policy_{tag}_width3d_scatter.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- depth
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    lx = np.log2(lens)
    Xg, Yg = np.meshgrid(lx, cs_sel, indexing="ij")
    off = dict(eagle3=-0.012, ddd=0.0, ours=0.012)
    for m in ("eagle3", "ddd", "ours"):
        scatter3d(ax, Xg, Yg, np.array(d[f"depth_{m}"])[:, cj], m, dy=off[m])
    ax.set_xlabel("sequence length ℓ", labelpad=8); ax.set_ylabel("confidence $c$ (high = easy)", labelpad=8)
    ax.set_zlabel("realised tree depth", labelpad=6)
    ax.set_xticks(lx[::2]); ax.set_xticklabels([str(int(v)) for v in lens[::2]]); ax.set_zlim(0, 10.5)
    ax.view_init(elev, azim + 8); ax.legend(loc="upper left", fontsize=10)
    ax.set_title(f"{NAMES[tag]}: tree depth (when the policy stops)", fontsize=12)
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"policy_{tag}_depth3d_scatter.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q14b"); ap.add_argument("--elev", type=float, default=24); ap.add_argument("--azim", type=float, default=-62)
    a = ap.parse_args(); main(a.tag, a.elev, a.azim)
