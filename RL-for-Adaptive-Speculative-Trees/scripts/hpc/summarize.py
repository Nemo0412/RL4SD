"""Acceptance length and speedup over vanilla at T=0, from results/<bench>/<name>_{policy,eagle3,vanilla}_t0.jsonl.

    python scripts/hpc/summarize.py [name ...]
"""
import glob
import json
import os
import sys

import numpy as np

BENCHES = ["mt_bench", "humaneval", "gsm8k"]
METHODS = ["eagle3", "policy"]


def stats(path):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l)["choices"][0] for l in open(path)]
    tok_s = np.mean([sum(c["new_tokens"]) / sum(c["wall_time"]) for c in rows])
    al = sum(sum(c["new_tokens"]) for c in rows) / sum(i + 1 for c in rows for i in c["idxs"])
    return tok_s, al


names = sys.argv[1:] or sorted({os.path.basename(p).rsplit("_", 2)[0]
                                for p in glob.glob("results/*/*_vanilla_t0.jsonl")})
header = f"{'model':<16}{'method':<9}" + "".join(f"{b:>20}" for b in BENCHES + ["average"])
print(header + "\n" + " " * 25 + "".join(f"{'AL':>10}{'speedup':>10}" for _ in BENCHES + ["average"]))
for name in names:
    for m in METHODS:
        cells, als, sps = [], [], []
        for b in BENCHES:
            base, s = stats(f"results/{b}/{name}_vanilla_t0.jsonl"), stats(f"results/{b}/{name}_{m}_t0.jsonl")
            if base and s:
                als.append(s[1]); sps.append(s[0] / base[0])
                cells.append(f"{s[1]:>10.2f}{s[0] / base[0]:>9.2f}x")
            else:
                cells.append(f"{'-':>10}{'-':>10}")
        avg = f"{np.mean(als):>10.2f}{np.mean(sps):>9.2f}x" if len(als) == len(BENCHES) else f"{'-':>10}{'-':>10}"
        print(f"{name:<16}{m:<9}" + "".join(cells) + avg)
