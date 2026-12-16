#!/usr/bin/env python3
"""Add one method's aggregated stats to figures/plot_data.json without touching the other entries.

export_plot_data.py rebuilds the whole file from results/, so running it on a machine that only has
some of the raw JSONLs (e.g. a DDD run done outside the HPC) would drop eagle3/policy. This reuses its
aggregate_mode() for a single (model, mode) and merges the result in.

    python scripts/hpc/merge_method.py dsr1_8b ddd --note "A100, tree-pattern stats only"

Speedup fields are only meaningful when results/<bench>/<model>_vanilla_t0.jsonl from the same machine exist.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_plot_data as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("mode")
    ap.add_argument("--note", default="")
    ap.add_argument("--benches", nargs="+", default=None, help="subset of benchmarks (default: all three)")
    a = ap.parse_args()
    if a.benches:
        E.BENCHES = a.benches  # aggregate_mode() reads the module-level list

    vanilla = {}
    for b in E.BENCHES:
        fp = E.RES_DIR / b / f"{a.model}_vanilla_t0.jsonl"
        if fp.exists():
            vanilla[b] = E.bench_metrics(fp)["tps"]
    agg = E.aggregate_mode(a.model, a.mode, vanilla)
    if agg is None:
        sys.exit(f"missing results/<bench>/{a.model}_{a.mode}_t0.jsonl for one of {E.BENCHES}")
    if not vanilla:
        agg["avg_speedup"] = None  # no same-machine vanilla run: speedup is undefined, not 0
    agg["benches"] = list(E.BENCHES)
    if a.note:
        agg["note"] = a.note

    data = json.load(open(E.OUT_PATH))
    data["models"][a.model]["methods"][a.mode] = agg
    with open(E.OUT_PATH, "w") as f:
        json.dump(data, f, indent=2)
    print(f"merged {a.model}/{a.mode}: {agg['n_cycles']} cycles, mean depth {agg['mean_depth']}, "
          f"mean T {agg['mean_verify_tokens']} -> {E.OUT_PATH}")


if __name__ == "__main__":
    main()
