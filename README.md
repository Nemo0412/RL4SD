# RL4SD — Adaptive Speculative Tree RL & Baselines

Reproduction and extension of cooperative MAPPO adaptive speculative decoding (`RL-for-Adaptive-Speculative-Trees`) with EAGLE-3 drafters and baselines (**DDD**, **LtD**, **RADAR**).

---

## 1. Quick Start: Plotting on Another Machine (No GPU / No Raw JSONLs Needed)

All aggregated empirical statistics from the held-out `T=0` evaluations (`MT-Bench`, `HumanEval`, `GSM8K`) are exported into a compact, self-contained JSON file:

```text
RL-for-Adaptive-Speculative-Trees/figures/plot_data.json   (~74 KB)
```

Both plotting scripts automatically detect when raw `results/` JSONLs are absent and read directly from `figures/plot_data.json` (zero hardcoded paths).

```bash
git clone https://github.com/Nemo0412/RL4SD.git
cd RL4SD

# Only matplotlib + numpy are required for plotting
pip install matplotlib numpy

# 1) Same-(Target, Draft) comparison: Fixed EAGLE-3 vs. Ours (MAPPO) + drafted/accepted depth curves
python RL-for-Adaptive-Speculative-Trees/scripts/hpc/plot_same_model_comparison.py --from-json

# 2) Learned tree topologies across models + Joint Policy P(depth d, verify budget T) heatmaps
python RL-for-Adaptive-Speculative-Trees/scripts/hpc/plot_tree_patterns.py --from-json
```

Outputs are saved (300 DPI `.png` + vector `.pdf`) to `RL-for-Adaptive-Speculative-Trees/figures/`:

| Output File | Script | What It Shows |
|---|---|---|
| `same_model_tree_comparison.{png,pdf}` | `scripts/hpc/plot_same_model_comparison.py` | **Apples-to-apples same `(Target, Draft)` comparison** (Row 1: `DeepSeek-R1-8B + EAGLE-3`; Row 2: `Vicuna-13B + EAGLE-3`): Fixed EAGLE-3 tree vs. Ours (MAPPO) tree vs. exact drafted-reach & accepted-depth survival curves. |
| `learned_tree_patterns.{png,pdf}` | `scripts/hpc/plot_tree_patterns.py` | Schematic tree topologies (verified top-$T$ core vs. pruned candidate pool) across Fixed EAGLE-3, DeepSeek-R1-8B (+15.4%), Vicuna-13B (+3.8%), and standalone Qwen3-8B+0.6B (+14.0%). |
| `learned_policy_heatmaps.{png,pdf}` | `scripts/hpc/plot_tree_patterns.py` | Empirical 2D joint policy distribution $P(\text{depth } d,\; \text{verify budget } T)$ across `DeepSeek-R1-8B`, `Vicuna-13B`, `Qwen3-8B+0.6B`, and `Qwen3-32B` (0.0% contrast), with Fixed EAGLE-3 `(d=8, T=60)` starred. |

### Figure Previews

![Same-(Target, Draft) Tree Comparison](RL-for-Adaptive-Speculative-Trees/figures/same_model_tree_comparison.png)

![Joint Policy Heatmaps](RL-for-Adaptive-Speculative-Trees/figures/learned_policy_heatmaps.png)

---

## 2. Writing Custom Plots with `figures/plot_data.json`

If you want to redesign figures on your own machine (e.g., different color palettes, NeurIPS/ICML column widths, per-benchmark subplots, or bar charts), load `RL-for-Adaptive-Speculative-Trees/figures/plot_data.json` directly:

```python
import json

with open("RL-for-Adaptive-Speculative-Trees/figures/plot_data.json") as f:
    data = json.load(f)

# Available model keys: "dsr1_8b", "vicuna13b", "q14b", "q32b", "q8_06b"
ds = data["models"]["dsr1_8b"]
eagle3 = ds["methods"]["eagle3"]
policy = ds["methods"]["policy"]

print("Speedup:", eagle3["avg_speedup"], "->", policy["avg_speedup"])
print("Draft reach d=1..10 (%):", policy["draft_reach_1_to_10"])
print("Accept reach d=1..10 (%):", policy["accept_reach_1_to_10"])
print("Top concrete patterns:", policy["top_patterns"][:3])
```

### Key Fields Inside `models[model_key]["methods"][mode]`

- `avg_al`, `avg_speedup`, `avg_draft_ms`, `avg_cycle_ms`: 3-benchmark averages (`mt_bench`, `humaneval`, `gsm8k`) at `T=0`.
- `per_bench[bench]`: per-benchmark `tps`, `al`, `speedup`, `cycle_ms`, `draft_ms`, `mean_depth`, `mean_verify_tokens`.
- `depth_dist_1_to_10`: `%` of cycles stopping at exact draft depth `d ∈ [1..10]` (`cnet_step`).
- `draft_reach_1_to_10`: `%` of cycles drafting at least layer `d` (`P(cnet_step >= d)`).
- `accept_reach_1_to_10`: `%` of cycles accepting the draft token from layer `d` (`P(pre_num >= d + 2)`, since `1` bonus token + `1` prefix layer token + `d` EA-step tokens).
- `pre_num_hist_1_to_12`: exact histogram of accepted tokens per cycle (`1..12`).
- `size_dist`: `%` of cycles choosing each verification budget in `meta["size_bins"] = [25, 50, 60, 75, 100, 125, 150, 175, 200]` (`dyn_tokens=110` clipped at `d=1` is bucketed into `100`).
- `joint_depth_size_pct`: `10 × 9` matrix of empirical $P(d, T)$ in `%`.
- `layer_ks`: per-layer expansion width stats (`L0..L10`: `mean`, `reach_pct`, `top` actions). *(Note: `vicuna13b` eval script did not log `dyn_layer_ks`; its training validation mean non-zero width is ~55.)*
- `top_patterns`: top-8 most frequent concrete `(depth, layer_ks, verify_tokens)` tree patterns with `%` share.

### Re-exporting `plot_data.json` on HPC (After New Runs / Baselines Finish)

Once `DDD`, `LtD`, `RADAR`, or new models (e.g., `Llama-3.1-8B-Instruct`, `Qwen3-8B`) finish on HPC, run:

```bash
python RL-for-Adaptive-Speculative-Trees/scripts/hpc/export_plot_data.py
```

Then re-run the plotting scripts and push the updated `figures/plot_data.json`.

---

## 3. Completed T=0 Benchmark Summary (H100 80GB)

Speedup is measured against vanilla autoregressive decoding (`naivegenerate`) on held-out `MT-Bench`, `HumanEval`, and `GSM8K` (80 questions each; RL policy trained on `sharegpt500`).

| Target Model | Drafter | Method | MT-Bench (AL / Spd) | HumanEval (AL / Spd) | GSM8K (AL / Spd) | Avg (AL / Spd) | Policy vs. EAGLE-3 |
|---|---|---|---:|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Llama-8B | EAGLE-3 | EAGLE-3 | 2.03 / 1.26× | 2.24 / 1.31× | 2.47 / 1.51× | 2.24 / 1.36× | — |
| DeepSeek-R1-Distill-Llama-8B | EAGLE-3 | **Policy** | 1.92 / 1.51× | 2.09 / 1.62× | 2.21 / 1.60× | 2.08 / 1.57× | **+15.4%** |
| Vicuna-13B-v1.3 | EAGLE-3 | EAGLE-3 | 7.12 / 4.18× | 8.30 / 5.04× | 6.74 / 4.08× | 7.39 / 4.43× | — |
| Vicuna-13B-v1.3 | EAGLE-3 | **Policy** | 8.08 / 4.33× | 9.64 / 5.22× | 7.72 / 4.24× | 8.48 / 4.60× | **+3.8%** |
| Qwen3-14B | EAGLE-3 | EAGLE-3 | 4.45 / 2.95× | 5.71 / 3.68× | 5.77 / 3.69× | 5.31 / 3.44× | — |
| Qwen3-14B | EAGLE-3 | **Policy** | 4.50 / 2.93× | 5.80 / 3.62× | 5.97 / 3.67× | 5.42 / 3.41× | −0.9% |
| Qwen3-32B | EAGLE-3 | EAGLE-3 | 4.47 / 3.42× | 5.42 / 4.05× | 5.82 / 4.24× | 5.24 / 3.90× | — |
| Qwen3-32B | EAGLE-3 | **Policy** | 4.63 / 3.41× | 5.75 / 4.01× | 6.27 / 4.26× | 5.55 / 3.90× | 0.0% |
| Qwen3-8B *(standalone contrast)* | Qwen3-0.6B | EAGLE-3 | — | — | — | 7.75 / 0.93× | — |
| Qwen3-8B *(standalone contrast)* | Qwen3-0.6B | **Policy** | — | — | — | 4.53 / 1.06× | **+14.0%** |

### Key Policy Insights
- **DeepSeek-R1-8B (+15.4%, Low-Acceptance Regime):** Fixed EAGLE-3 wastes layers `d=3..8` (`<8%` accepted). RL cuts drafting to `d=1` (`80.6%`) / `d=2` (`19.4%`, widened to `k=71`) and concentrates verify budget (`T=100/175`), slashing draft latency `11.3 → 3.8 ms` (`-65%`) while boosting `d=1` acceptance (`33.5% → 37.3%`).
- **Vicuna-13B (+3.8%, High-Acceptance Regime):** `47.3%` of Fixed EAGLE-3 cycles hit the hard `d=8` ceiling. RL pushes `41.4%` of cycles to `d=10` and raises verify budget to `T=175` (`74.3%` of cycles; `T=75` slim spine on `20%` high-confidence `d=10` cycles), unlocking `33.3%` acceptance all the way at `d=10` (`AL 7.39 → 8.48`).
- **Qwen3-14B / 32B (Flat):** RL learns task-adaptive depth (`MT-Bench < HumanEval < GSM8K`), but wide mid-layer expansion (`k=60–90`) keeps draft latency near baseline while larger verify budgets (`T=74–103`) offset the modest AL gain.

---

## 4. Repository Structure

```text
RL4SD/
├── README.md
├── RL-for-Adaptive-Speculative-Trees/
│   ├── rl/                         # Cooperative MAPPO width + size agents (rl_joint.py)
│   ├── eagle/                      # EAGLE-3 models + DDD baseline (cnets.py, gen_ea_answer_*.py)
│   ├── scripts/
│   │   ├── eval/eval.sh            # Supports eagle3, policy, vanilla, and ddd modes
│   │   └── hpc/                    # Slurm scripts, summarize.py, export_plot_data.py, plot_*.py
│   └── figures/                    # plot_data.json + rendered PNG/PDF figures
└── baselines/
    ├── LtD/                        # Learning-to-Draft baseline + scripts/hpc/
    └── RADAR/                      # RADAR offline tree baseline + scripts/hpc/
```
