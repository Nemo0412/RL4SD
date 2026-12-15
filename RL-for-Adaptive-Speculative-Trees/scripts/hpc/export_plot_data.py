#!/usr/bin/env python3
"""Export compact aggregated plotting data from evaluation JSONLs to figures/plot_data.json.
This lets plotting scripts run on any laptop/machine without copying large raw JSONL files.
"""

import collections
import json
import os
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results"
OUT_PATH = REPO_ROOT / "figures" / "plot_data.json"
BENCHES = ["mt_bench", "humaneval", "gsm8k"]
SIZE_BINS = [25, 50, 60, 75, 100, 125, 150, 175, 200]
MODELS = {
    "dsr1_8b": {
        "display_name": "DeepSeek-R1-Distill-Llama-8B",
        "draft": "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B",
        "type": "eagle3",
    },
    "vicuna13b": {
        "display_name": "Vicuna-13B-v1.3",
        "draft": "yuhuili/EAGLE3-Vicuna1.3-13B",
        "type": "eagle3",
    },
    "q14b": {
        "display_name": "Qwen3-14B",
        "draft": "AngelSlim/Qwen3-14B_eagle3",
        "type": "eagle3",
    },
    "q32b": {
        "display_name": "Qwen3-32B",
        "draft": "AngelSlim/Qwen3-32B_eagle3",
        "type": "eagle3",
    },
    "q8_06b": {
        "display_name": "Qwen3-8B + Qwen3-0.6B (standalone)",
        "draft": "Qwen/Qwen3-0.6B",
        "type": "standalone",
    },
}


def bench_metrics(fp):
    toks, wt, cyc = 0, 0.0, 0
    ds, ts, pns, dts, lks = [], [], [], [], []
    with open(fp) as f:
        for line in f:
            c = json.loads(line)["choices"][0]
            toks += sum(c["new_tokens"])
            wt += sum(c["wall_time"])
            cyc += sum(c["idxs"])
            ds.extend(c.get("dyn_depths", []))
            ts.extend(c.get("dyn_tokens", []))
            pns.extend(c.get("pre_num", []))
            dts.extend(c.get("dtimes", []))
            lks.extend(c.get("dyn_layer_ks", []))
    return {
        "tokens": toks,
        "wall_time": wt,
        "cycles": cyc,
        "tps": toks / wt if wt > 0 else 0.0,
        "al": toks / cyc if cyc > 0 else 0.0,
        "cycle_ms": 1000.0 * wt / cyc if cyc > 0 else 0.0,
        "draft_ms": 1000.0 * float(np.mean(dts)) if dts else 0.0,
        "ds": ds,
        "ts": ts,
        "pns": pns,
        "dts": dts,
        "lks": lks,
    }


def aggregate_mode(model_key, mode, vanilla_tps_by_bench):
    per_bench = {}
    all_ds, all_ts, all_pns, all_dts, all_lks = [], [], [], [], []
    tot_tok, tot_wt, tot_cyc = 0, 0.0, 0

    for b in BENCHES:
        fp = RES_DIR / b / f"{model_key}_{mode}_t0.jsonl"
        if not fp.exists():
            return None
        m = bench_metrics(fp)
        vtps = vanilla_tps_by_bench.get(b, 0.0)
        spd = m["tps"] / vtps if vtps > 0 else 0.0
        per_bench[b] = {
            "tps": round(m["tps"], 2),
            "al": round(m["al"], 2),
            "speedup": round(spd, 2),
            "cycle_ms": round(m["cycle_ms"], 2),
            "draft_ms": round(m["draft_ms"], 2),
            "mean_depth": round(float(np.mean(m["ds"])), 2) if m["ds"] else None,
            "mean_verify_tokens": round(float(np.mean(m["ts"])), 1) if m["ts"] else None,
        }
        all_ds.extend(m["ds"])
        all_ts.extend(m["ts"])
        all_pns.extend(m["pns"])
        all_dts.extend(m["dts"])
        all_lks.extend(m["lks"])
        tot_tok += m["tokens"]
        tot_wt += m["wall_time"]
        tot_cyc += m["cycles"]

    darr = np.array(all_ds, dtype=float)
    parr = np.array(all_pns, dtype=float)
    n_d = len(all_ds)

    depth_dist = [round(100.0 * float(np.mean(darr == d)), 2) for d in range(1, 11)] if n_d else []
    draft_reach = [round(100.0 * float(np.mean(darr >= d)), 2) for d in range(1, 11)] if n_d else []
    accept_reach = [round(100.0 * float(np.mean(parr >= d + 2)), 2) for d in range(1, 11)] if len(parr) else []
    pre_num_hist = {str(k): round(100.0 * float(np.mean(parr == k)), 2) for k in range(1, 13)} if len(parr) else {}

    # Size distribution & 2D joint P(d, T) matrix (depth 1..10 x SIZE_BINS)
    # Note: 110 is clipped total_candidates at depth=1 when chosen T>=125 -> bucketed into 100
    t_counter = collections.Counter()
    joint = np.zeros((10, len(SIZE_BINS)), dtype=float)
    for d, t in zip(all_ds, all_ts):
        t_bin = 100 if t == 110 else t
        t_counter[t_bin] += 1
        if 1 <= d <= 10 and t_bin in SIZE_BINS:
            joint[d - 1, SIZE_BINS.index(t_bin)] += 1
    size_dist = [round(100.0 * t_counter[b] / max(1, n_d), 2) for b in SIZE_BINS]
    joint_pct = [[round(100.0 * joint[r, c] / max(1, n_d), 2) for c in range(len(SIZE_BINS))] for r in range(10)]

    # Layer-wise width profile & top concrete patterns
    layer_ks_stats = {}
    if all_lks:
        by_l = collections.defaultdict(list)
        for seq in all_lks:
            for idx, val in enumerate(seq):
                by_l[idx].append(val)
        for idx in sorted(by_l):
            vals = by_l[idx]
            top = collections.Counter(vals).most_common(3)
            layer_ks_stats[f"L{idx}"] = {
                "mean": round(float(np.mean(vals)), 1),
                "reach_pct": round(100.0 * len(vals) / max(1, n_d), 2),
                "top": [[int(v), round(100.0 * cnt / len(vals), 1)] for v, cnt in top],
            }

    top_patterns = []
    if all_lks:
        pats = collections.Counter()
        for d, lk, t in zip(all_ds, all_lks, all_ts):
            t_bin = 100 if t == 110 else t
            pats[(int(d), tuple(int(x) for x in lk), int(t_bin))] += 1
        for (d, lk, t), cnt in pats.most_common(8):
            top_patterns.append({
                "depth": d,
                "layer_ks": list(lk),
                "verify_tokens": t,
                "pct": round(100.0 * cnt / max(1, n_d), 2),
            })

    return {
        "n_cycles": n_d,
        "avg_al": round(float(np.mean([per_bench[b]["al"] for b in BENCHES])), 2),
        "avg_speedup": round(float(np.mean([per_bench[b]["speedup"] for b in BENCHES])), 2),
        "avg_draft_ms": round(1000.0 * float(np.mean(all_dts)), 2) if all_dts else 0.0,
        "avg_cycle_ms": round(1000.0 * tot_wt / max(1, tot_cyc), 2),
        "mean_depth": round(float(np.mean(darr)), 2) if n_d else None,
        "std_depth": round(float(np.std(darr)), 2) if n_d else None,
        "mean_verify_tokens": round(float(np.mean(all_ts)), 1) if all_ts else None,
        "std_verify_tokens": round(float(np.std(all_ts)), 1) if all_ts else None,
        "per_bench": per_bench,
        "depth_dist_1_to_10": depth_dist,
        "draft_reach_1_to_10": draft_reach,
        "accept_reach_1_to_10": accept_reach,
        "pre_num_hist_1_to_12": pre_num_hist,
        "size_dist": size_dist,
        "joint_depth_size_pct": joint_pct,
        "layer_ks": layer_ks_stats,
        "top_patterns": top_patterns,
    }


def main():
    out = {
        "meta": {
            "temperature": 0,
            "benchmarks": BENCHES,
            "depths": list(range(1, 11)),
            "size_bins": SIZE_BINS,
            "note": (
                "Layer d (cnet_step=d) generates draft token at position d+1 after prefix layer 1, "
                "which is accepted iff pre_num >= d + 2 (1 bonus + 1 prefix + d EA-step tokens). "
                "dyn_tokens=110 (clipped at depth=1 total_candidates) is bucketed into T=100."
            ),
        },
        "models": {},
    }

    for key, info in MODELS.items():
        vanilla_tps = {}
        for b in BENCHES:
            vfp = RES_DIR / b / f"{key}_vanilla_t0.jsonl"
            if vfp.exists():
                vanilla_tps[b] = bench_metrics(vfp)["tps"]
        entry = dict(info)
        entry["vanilla_tps"] = {b: round(v, 2) for b, v in vanilla_tps.items()}
        entry["methods"] = {}
        for mode in ["eagle3", "policy", "ddd"]:
            agg = aggregate_mode(key, mode, vanilla_tps)
            if agg is not None:
                entry["methods"][mode] = agg
        if "eagle3" in entry["methods"] and "policy" in entry["methods"]:
            e_spd = entry["methods"]["eagle3"]["avg_speedup"]
            p_spd = entry["methods"]["policy"]["avg_speedup"]
            entry["policy_vs_eagle3_pct"] = round(100.0 * (p_spd / e_spd - 1.0), 1)
        out["models"][key] = entry

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Exported {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
