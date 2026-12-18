#!/usr/bin/env python3
"""T=0 speedup/AL comparison: Ours (best HP) vs EAGLE-3 / DDD / LtD / RADAR.

Best HP (from stage-1+2 search on q14b & Vicuna): --ent_coef 0.01 --lr 3e-4  (tag e01_lr3).
Ours numbers come from results/*/f1_<model>_policy_t0.jsonl.
"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
LTD = ROOT.parent / "baselines" / "LtD" / "results"
RAD = ROOT.parent / "baselines" / "RADAR" / "results"
B = ["mt_bench", "humaneval", "gsm8k"]
MODELS = {
    "q14b":      dict(ours="f1_q14b", eagle="q14b", ddd="q14b", ltd="q14b", radar=None, vanilla="q14b"),
    "q32b":      dict(ours="f1_q32b", eagle="q32b", ddd="q32b", ltd="q32b", radar=None, vanilla="q32b"),
    "vicuna13b": dict(ours="f1_vicuna13b", eagle="vicuna13b", ddd="vicuna13b", ltd="vicuna13", radar="vicuna13", vanilla="vicuna13b"),
    "dsr1_8b":   dict(ours="f1_dsr1_8b", eagle="dsr1_8b", ddd="dsr1_8b", ltd="dsr1", radar="dsr1", vanilla="dsr1_8b"),
    "llama31_8b": dict(ours="llama31_8b", eagle="llama31_8b", ddd="llama31_8b", ltd=None, radar=None, vanilla="llama31_8b"),
    "q8b":       dict(ours="q8b", eagle="q8b", ddd="q8b", ltd=None, radar=None, vanilla="q8b"),
    "q30a3b":    dict(ours="q30a3b", eagle="q30a3b", ddd="q30a3b", ltd=None, radar=None, vanilla="q30a3b"),
    "gptoss20b": dict(ours="gptoss20b", eagle="gptoss20b", ddd="gptoss20b", ltd=None, radar=None, vanilla="gptoss20b"),
}


def st(p):
    p = Path(p)
    if not p.exists():
        return None
    rows = [json.loads(l)["choices"][0] for l in open(p)]
    def toks(c): return sum(c["new_tokens"]) if isinstance(c["new_tokens"], list) else c["new_tokens"]
    def wt(c):
        w = c["wall_time"]; return sum(w) if isinstance(w, list) else float(w)
    def idxs(c):
        ix = c.get("idxs", c.get("idx", [])); return ix if isinstance(ix, list) else [ix]
    tok_s = float(np.mean([toks(c) / max(wt(c), 1e-9) for c in rows]))
    den = sum(i + 1 for c in rows for i in idxs(c))
    al = float(sum(toks(c) for c in rows) / den) if den else float("nan")
    return tok_s, al, len(rows)


def path(kind, key, b):
    if kind == "ours":   return R / b / f"{key}_policy_t0.jsonl"
    if kind == "eagle":  return R / b / f"{key}_eagle3_t0.jsonl"
    if kind == "ddd":    return R / b / f"{key}_ddd_t0.jsonl"
    if kind == "ltd":    return LTD / b / f"{key}_ltd_t0.jsonl"
    if kind == "radar":  return RAD / b / f"{key}_radar_t0.jsonl"
    if kind == "vanilla":return R / b / f"{key}_vanilla_t0.jsonl"


def main():
    print(f"{'model':10} {'method':10} {'mt_bench':>8} {'humaneval':>10} {'gsm8k':>8} {'avg_sp':>8} {'avg_AL':>7}")
    print("-" * 72)
    for m, ids in MODELS.items():
        base = {b: st(path("vanilla", ids["vanilla"], b)) for b in B}
        for kind, label in [("eagle", "EAGLE-3"), ("ddd", "DDD"), ("ltd", "LtD"),
                            ("radar", "RADAR"), ("ours", "Ours")]:
            key = ids[kind]
            if key is None:
                print(f"{m:10} {label:10} {'—':>8} {'—':>10} {'—':>8} {'—':>8} {'—':>7}"); continue
            sps, als, cells = [], [], []
            for b in B:
                s, v = st(path(kind, key, b)), base[b]
                if s and v:
                    sp = s[0] / v[0]; sps.append(sp); als.append(s[1]); cells.append(f"{sp:8.2f}")
                else:
                    cells.append(f"{'—':>8}")
            avg = f"{np.mean(sps):8.2f}" if len(sps) == 3 else f"{'—':>8}"
            al  = f"{np.mean(als):7.2f}" if len(als) == 3 else f"{'—':>7}"
            print(f"{m:10} {label:10}{''.join(cells)} {avg} {al}")
        print()
    print("Ours = f1_* with best HP: --ent_coef 0.01 --lr 3e-4 (260k steps, val-selected ckpt).")
    print("Speedup = tokens/s / vanilla tokens/s at T=0.  '—' = not available yet.")


if __name__ == "__main__":
    main()
