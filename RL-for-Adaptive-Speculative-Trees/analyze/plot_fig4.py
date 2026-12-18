# Figure-4-style behaviour plot (Depth / Width / Size) comparing EAGLE-3, DDD and the learned policy on one model,
# from analyze/record_fig4.py outputs.
#   python analyze/plot_fig4.py [--tag q14b] [--name "Qwen3-14B"]
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="q14b"); ap.add_argument("--name", default="Qwen3-14B")
a = ap.parse_args()
METHODS = [("eagle3", "EAGLE-3", "#7f7f7f", "s"), ("ddd", "DDD", "#1f77b4", "^"), ("policy", "Ours", "#d62728", "o")]


def binned(x, y, edges, min_n=30):
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.digitize(x, edges) - 1
    cx, my, lo, hi = [], [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() < min_n: continue
        v = y[m]; se = v.std(ddof=1) / np.sqrt(len(v))
        cx.append(x[m].mean()); my.append(v.mean()); lo.append(v.mean() - 1.96 * se); hi.append(v.mean() + 1.96 * se)
    return np.array(cx), np.array(my), np.array(lo), np.array(hi)


def line(ax, x, y, edges, col, mk, lab, scale=1.0):
    cx, my, lo, hi = binned(x, y, edges)
    if len(cx) == 0: return
    ax.plot(cx, my * scale, "-", marker=mk, color=col, ms=4, lw=1.8, label=lab)
    ax.fill_between(cx, lo * scale, hi * scale, color=col, alpha=0.18, lw=0)


D = {}
for m, *_ in METHODS:
    f = ROOT / "analysis" / "data" / f"fig4_{a.tag}_{m}.json"
    if f.exists(): D[m] = json.load(open(f))

fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
(ax_p, ax_d, ax_g), (ax_w, ax_sg, ax_sz) = axes
gap_edges = np.arange(0, 26, 1.5)
for m, lab, col, mk in METHODS:
    if m not in D: continue
    w = [r for r in D[m]["width"] if "k" in r and r["n"] > 1]
    stop = np.array([r["k"] == 0 for r in w], float)
    bp, dep, gap = (np.array([r[k] for r in w], float) for k in ("best_p", "s", "gap"))
    line(ax_p, bp, stop, np.linspace(0, 1, 11), col, mk, lab, 100)
    line(ax_d, dep + 1, stop, np.arange(0.5, 10.5, 1), col, mk, lab, 100)
    line(ax_g, gap, stop, gap_edges, col, mk, lab, 100)
    cont = stop == 0
    line(ax_w, gap[cont], np.array([r["k"] for r in w], float)[cont], gap_edges, col, mk, lab)
    s = D[m]["size"]
    gain, sgap, size = (np.array([r[k] if r[k] is not None else np.nan for r in s], float) for k in ("gain", "gap", "size"))
    line(ax_sg, gain, size, np.linspace(0, max(2.5, np.nanpercentile(gain, 99)), 13), col, mk, lab)
    ok = ~np.isnan(sgap)
    line(ax_sz, sgap[ok], size[ok], np.arange(0, 16, 1.0), col, mk, lab)

for ax, xl in [(ax_p, "Best path probability"), (ax_d, "Draft tree depth"), (ax_g, "Log-probability gap")]:
    ax.set_xlabel(xl); ax.set_ylim(-3, 103); ax.grid(alpha=.3)
ax_p.set_ylabel("Stop rate (%)"); ax_p.set_title("Depth", loc="left", fontweight="bold")
ax_w.set_xlabel("Log-probability gap"); ax_w.set_ylabel("Mean width\nwhen continuing"); ax_w.grid(alpha=.3)
ax_w.set_title("Width", loc="left", fontweight="bold")
ax_sg.set_xlabel("Gain in expected tokens"); ax_sg.set_ylabel("Mean verification\nsize"); ax_sg.grid(alpha=.3)
ax_sg.set_title("Size", loc="left", fontweight="bold")
ax_sz.set_xlabel("Log-probability gap"); ax_sz.grid(alpha=.3)
h, l = ax_p.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
fig.suptitle(f"{a.name}: behaviour of EAGLE-3, DDD and the learned policy (T=0, MT-Bench + GSM8K + HumanEval)", y=1.05, fontsize=11)
fig.tight_layout()
out = ROOT / "figures" / f"fig4_behaviour_{a.tag}"
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=170, bbox_inches="tight")
print("saved", f"{out}.png")
