#!/usr/bin/env python3
"""3-D policy visualisation: how EAGLE-3 (fixed), DDD (rule) and our learned policy choose tree WIDTH and DEPTH.

  fig 1  width : K(depth d, draft confidence c) at a fixed sequence length        (3 panels: EAGLE-3 | DDD | Ours)
  fig 2  depth : realised draft depth(sequence length l, draft confidence c)       (3 panels)

c = mean top-1 token probability of the draft model (drives q_v and the cumulative path probability q̄_v ~ c^d).
Grids are computed on CPU by policy_probe.py and cached in figures/policy3d_data_<tag>.json, so
`python plot_policy_3d.py --from-json --tag q14b` re-plots anywhere with just numpy + matplotlib.
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
CS = np.round(np.linspace(0.25, 0.95, 15), 3)
LENS = [32, 64, 128, 256, 512, 1024, 2048, 4096]
DS = list(range(0, 10))
NSEED = 24
MIN_REACH = 0.25   # only show policy widths on states that our policy reaches in >=25% of its own rollouts

MODELS = {"q14b": ("hp2_q14b_e01_lr3_joint", "Qwen3-14B"),
          "vicuna13b": ("hp2_vicuna13b_e01_lr3_joint", "Vicuna-13B"),
          "q32b": ("f1_q32b_joint", "Qwen3-32B"),
          "dsr1_8b": ("f1_dsr1_8b_joint", "DeepSeek-R1-8B")}


def compute(ckpt_dir, seq_len_fixed):
    import torch
    torch.set_num_threads(1)
    import policy_probe as P
    z, step = P.best_ckpt(ROOT / "checkpoints" / ckpt_dir)
    pol = P.WidthPolicy(z)
    out = dict(ckpt=ckpt_dir, step=step, cs=CS.tolist(), lens=LENS, ds=DS, seq_len_fixed=seq_len_fixed)
    rng = np.random.default_rng(0)

    # ---- width surface K(d, c): decisions on the policy's *own* rollouts (so only reached states are shown)
    K = np.full((len(DS), len(CS)), np.nan); reach = np.zeros_like(K); qbar = np.full_like(K, np.nan)
    Kb = {m: np.zeros_like(K) for m in ("eagle3", "ddd")}
    for j, c in enumerate(CS):
        ks = [[] for _ in DS]; qs = [[] for _ in DS]
        for _ in range(NSEED):
            r = P.rollout("ours", c, seq_len_fixed, rng, pol)
            for d, w in enumerate(r["widths"]):
                ks[d].append(w); qs[d].append(r["qbar"][d] if d < len(r["qbar"]) else np.nan)
        for d in DS:
            reach[d, j] = len(ks[d]) / NSEED
            if ks[d]:
                K[d, j] = np.mean(ks[d]); qbar[d, j] = np.nanmean(qs[d])
        for m in ("eagle3", "ddd"):  # baselines: width 10 while they keep drafting, 0 once they stop
            rr = [P.rollout(m, c, seq_len_fixed, rng) for _ in range(NSEED)]
            for d in DS:
                Kb[m][d, j] = np.mean([10.0 if r["depth"] > d + 1 else 0.0 for r in rr])  # width applied to the next layer
    out.update(width_ours=K.tolist(), reach_ours=reach.tolist(), qbar_ours=qbar.tolist(),
               width_eagle3=Kb["eagle3"].tolist(), width_ddd=Kb["ddd"].tolist())

    # ---- depth surface depth(l, c)
    D = {m: np.zeros((len(LENS), len(CS))) for m in ("eagle3", "ddd", "ours")}
    for i, L in enumerate(LENS):
        for j, c in enumerate(CS):
            for m in D:
                D[m][i, j] = np.mean([P.rollout(m, c, L, rng, pol)["depth"] for _ in range(NSEED)])
    out.update({f"depth_{m}": v.tolist() for m, v in D.items()})

    # ---- how much does each input matter? mean |ΔK| when one input sweeps its range on reference states
    sens = {}
    base = [(c, d) for c in CS[::2] for d in (1, 2, 3, 5)]
    def K_at(c, d, L, rng):
        k, _ = P.width_at_ref_state(pol, c, d, L, rng); return k
    r2 = np.random.default_rng(1)
    sens["seq_len"] = float(np.mean([np.std([K_at(c, d, L, np.random.default_rng(7)) for L in LENS]) for c, d in base]))
    sens["depth"] = float(np.mean([np.std([K_at(c, dd, 512, np.random.default_rng(7)) for dd in DS]) for c in CS[::2]]))
    sens["confidence(q, q_bar)"] = float(np.mean([np.std([K_at(c, d, 512, np.random.default_rng(7)) for c in CS]) for d in (1, 2, 3, 5)]))
    out["sensitivity_std_of_K"] = sens
    print("sensitivity (std of K when one input sweeps its range):", sens)
    return out


def plot(data, name, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    cs = np.array(data["cs"]); lens = np.log2(np.array(data["lens"])); ds = np.array(data["ds"])
    ticks_c = [0.3, 0.5, 0.7, 0.9]
    titles = ["EAGLE-3 (fixed: depth 8, width 10)", "DDD (rule: width 10, depth 10, early-stop)", "Ours (learned policy)"]
    cols = dict(eagle3="#7f7f7f", ddd="#1f77b4", ours="#d62728")

    # ---------------------------------------------------------------- Fig 1: width
    fig = plt.figure(figsize=(19, 6.2))
    X, Y = np.meshgrid(ds, cs, indexing="ij")
    for p, m in enumerate(("eagle3", "ddd", "ours")):
        ax = fig.add_subplot(1, 3, p + 1, projection="3d")
        Z = np.array(data[f"width_{m}"], dtype=float)
        if m == "ours":
            reach = np.array(data["reach_ours"]); Z = np.where(reach >= MIN_REACH, np.array(data["width_ours"], dtype=float), np.nan)
        Zm = np.ma.masked_invalid(Z)
        ax.plot_surface(X, Y, Zm, cmap="viridis", vmin=0, vmax=100, edgecolor="k", linewidth=0.2, antialiased=True, alpha=0.95)
        ax.set_xlabel("depth $d$", labelpad=6); ax.set_ylabel("confidence $c$ (≈$q_v$)", labelpad=8); ax.set_zlabel("width $K$ (0 = stop)", labelpad=4)
        ax.set_zlim(0, 100); ax.set_yticks(ticks_c); ax.set_xticks([0, 2, 4, 6, 8]); ax.view_init(26, -58)
        ax.set_title(titles[p], fontsize=11, color=cols[m], fontweight="bold")
    fig.suptitle(f"{name}: tree WIDTH chosen by each policy  (seq. len ℓ = {data['seq_len_fixed']}; mean of {NSEED} random drafts; "
                 "ours shown only on states it actually reaches;  cumulative path prob. $\\bar q_v \\approx c^d$)", fontsize=12, y=1.02)
    fig.subplots_adjust(left=0.02, right=0.93, wspace=0.16, top=0.97, bottom=0.0)
    sm = cm.ScalarMappable(cmap="viridis"); sm.set_clim(0, 100)
    fig.colorbar(sm, cax=fig.add_axes([0.955, 0.25, 0.01, 0.5]), label="width K")
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"{fname}_width3d.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- Fig 2: depth
    fig = plt.figure(figsize=(19, 6.2))
    X, Y = np.meshgrid(lens, cs, indexing="ij")
    for p, m in enumerate(("eagle3", "ddd", "ours")):
        ax = fig.add_subplot(1, 3, p + 1, projection="3d")
        Z = np.array(data[f"depth_{m}"])
        ax.plot_surface(X, Y, Z, cmap="plasma", vmin=0, vmax=10, edgecolor="k", linewidth=0.2, antialiased=True, alpha=0.95)
        ax.set_xlabel("sequence length ℓ", labelpad=8); ax.set_ylabel("draft confidence $c$", labelpad=8); ax.set_zlabel("realised depth", labelpad=4)
        ax.set_xticks(lens[::2]); ax.set_xticklabels([str(int(2 ** v)) for v in lens[::2]])
        ax.set_zlim(0, 10); ax.set_yticks(ticks_c); ax.view_init(26, -125)
        ax.set_title(titles[p], fontsize=11, color=cols[m], fontweight="bold")
    fig.suptitle(f"{name}: tree DEPTH (first K=0 stops drafting; cap D=10) as a function of ℓ and draft confidence", fontsize=12, y=1.02)
    fig.subplots_adjust(left=0.02, right=0.93, wspace=0.16, top=0.97, bottom=0.0)
    sm = cm.ScalarMappable(cmap="plasma"); sm.set_clim(0, 10)
    fig.colorbar(sm, cax=fig.add_axes([0.955, 0.25, 0.01, 0.5]), label="depth")
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"{fname}_depth3d.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q14b", choices=list(MODELS))
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--from-json", action="store_true")
    a = ap.parse_args()
    sys_path = str(Path(__file__).parent)
    import sys; sys.path.insert(0, sys_path)
    jf = FIG / f"policy3d_data_{a.tag}.json"
    if a.from_json:
        data = json.load(open(jf))
    else:
        data = compute(a.ckpt_dir or MODELS[a.tag][0], a.seq_len)
        json.dump(data, open(jf, "w"))
    plot(data, MODELS[a.tag][1], f"policy_{a.tag}")
    print("saved", FIG / f"policy_{a.tag}_width3d.png", FIG / f"policy_{a.tag}_depth3d.png")
