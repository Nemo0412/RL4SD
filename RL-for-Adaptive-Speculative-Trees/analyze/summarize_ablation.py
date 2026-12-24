#!/usr/bin/env python3
"""Print paper-ready Policy Ablation and Pipeline/System Ablation tables."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
B = ["mt_bench", "humaneval", "gsm8k"]
OURS_TAG = {
    "dsr1_8b": "f1_dsr1_8b",
    "q14b": "f1_q14b",
    "q8b": "q8b",
    "llama31_8b": "llama31_8b",
    "q32b": "s3_q32b_data",
}


def stats(p: Path):
    if not p.exists():
        return None
    rows = [json.loads(l)["choices"][0] for l in open(p)]
    if not rows:
        return None
    toks = lambda c: sum(c["new_tokens"]) if isinstance(c["new_tokens"], list) else c["new_tokens"]
    wt = lambda c: sum(c["wall_time"]) if isinstance(c["wall_time"], list) else float(c["wall_time"])
    idxs = lambda c: c.get("idxs", c.get("idx", [])) if isinstance(c.get("idxs", c.get("idx", [])), list) else [c.get("idxs", c.get("idx", 0))]
    tok_s = float(np.mean([toks(c) / max(wt(c), 1e-9) for c in rows]))
    den = sum(i + 1 for c in rows for i in idxs(c))
    al = float(sum(toks(c) for c in rows) / den) if den else float("nan")
    return tok_s, al, len(rows)


def print_policy_table():
    print("================ POLICY COMPONENT ABLATION (T=0, 80q x 3) ================")
    print(f"{'model':11} {'variant':18} {'mt_bench':>8} {'humaneval':>10} {'gsm8k':>8} {'avg_sp':>8} {'vs_E3':>8} {'avg_AL':>7}")
    print("-" * 84)
    for m, otag in OURS_TAG.items():
        base = {b: stats(R / b / f"{m}_vanilla_t0.jsonl") for b in B}
        e3_sp = None
        rows_spec = [
            ("EAGLE-3 (fixed)", lambda b: R / b / f"{m}_eagle3_t0.jsonl"),
            ("+ Size only (V)", lambda b: R / b / f"abl_{m}_V_t0.jsonl"),
            ("+ Depth only (D)", lambda b: R / b / f"abl_{m}_D_t0.jsonl"),
            ("+ Width only (W)", lambda b: R / b / f"abl_{m}_W_t0.jsonl"),
            ("+ Depth+Size (VD)", lambda b: R / b / f"abl_{m}_VD_t0.jsonl"),
            ("Ours Full (W+V)", lambda b: R / b / f"{otag}_policy_t0.jsonl"),
        ]
        has_any_abl = any((R / b / f"abl_{m}_{ab}_t0.jsonl").exists() for b in B for ab in ("V", "D", "W", "VD"))
        if not has_any_abl:
            continue
        for label, fn in rows_spec:
            sps, als, cells = [], [], []
            for b in B:
                s, v = stats(fn(b)), base[b]
                if s and v:
                    sp = s[0] / v[0]; sps.append(sp); als.append(s[1]); cells.append(f"{sp:8.2f}")
                else:
                    cells.append(f"{'—':>8}")
            avg = np.mean(sps) if len(sps) == 3 else None
            if label.startswith("EAGLE-3") and avg is not None:
                e3_sp = avg
            delta = f"{100*(avg/e3_sp - 1):+7.2f}%" if (avg is not None and e3_sp) else f"{'—':>8}"
            avg_s = f"{avg:8.2f}" if avg is not None else f"{'—':>8}"
            al_s = f"{np.mean(als):7.2f}" if len(als) == 3 else f"{'—':>7}"
            print(f"{m:11} {label:18}{''.join(cells)} {avg_s} {delta} {al_s}")
        print()


def print_pipeline_table():
    print("================ PIPELINE & SYSTEM ABLATION (SAME TREES) ================")
    files = sorted((R / "ablation").glob("*_pipeline.json"))
    if not files:
        print("  (no pipeline ablation json files yet)")
        return
    print(f"{'model':11} {'E3':>7} {'E(Eag)':>7} {'S(Grph)':>7} {'P0(1st)':>7} {'P(Mst)':>7} {'R(Orcl)':>7} | {'Policy':>7} {'Graph':>7} {'1st':>6} {'Mst':>6} {'SysTot':>7} {'RemOH':>6}")
    print("-" * 116)
    for f in files:
        m = f.name.replace("_pipeline.json", "")
        data = json.load(open(f))
        ov = data["overall"]["modes"]
        d = data["overall"]["decomposition"]
        p0 = f"{ov['P0']['tok_s']:7.1f}" if "P0" in ov else f"{'—':>7}"
        p0s = f"{d['single_stream_pipe_P0_vs_S_pct']:+5.2f}%" if "single_stream_pipe_P0_vs_S_pct" in d else f"{'—':>6}"
        pm = f"{d['multi_stream_P_vs_P0_pct']:+5.2f}%" if "multi_stream_P_vs_P0_pct" in d else f"{'—':>6}"
        print(
            f"{m:11} {ov['EAGLE3']['tok_s']:7.1f} {ov['E']['tok_s']:7.1f} {ov['S']['tok_s']:7.1f} "
            f"{p0} {ov['P']['tok_s']:7.1f} {ov['R']['tok_s']:7.1f} | "
            f"{d['pure_policy_vs_eagle3_pct']:+6.2f}% {d['cuda_graph_S_vs_E_pct']:+6.2f}% "
            f"{p0s} {pm} {d['total_system_P_vs_E_pct']:+6.2f}% "
            f"{d['remaining_overhead_P_vs_R_pct']:5.2f}%"
        )


if __name__ == "__main__":
    print_policy_table()
    print_pipeline_table()
