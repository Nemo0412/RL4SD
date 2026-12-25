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

## 3. Policy + System Co-Design (v2): Changes & Qwen3-8B Results (GH200)

In v2 we jointly co-design the **inference runtime** and the **MAPPO adaptive tree policy** (`RL-for-Adaptive-Speculative-Trees`) so the RL controller is trained directly against the true low-latency execution curve of deep/wide trees (`depth ≤ 12`, `width ≤ 30`, `verify budget T ≤ 255`).

### 3.1 Summary of Code Changes (`8c6685a`)

1. **Opt 1 — Zero-Copy Tree Verification & Zero-Sync Rejection Sampling (`eagle/model/utils.py`, `ea_model.py`, `rl/rl_joint.py`)**:
   - `tree_decoding(..., greedy=True)` returns raw 2D logits `[T+1, V]` instead of materializing `[leaf_num, max_depth, V]` (~450 MB wasted copy at `T=255`).
   - `evaluate_posterior()` at `T=0` computes `argmax` once on `[T+1, V]` and gathers 1D indices; at `T>0` replaces the per-leaf `gtp = gtp / gtp.sum()` GPU-sync loop with an algebraically identical fp32 zero-sync fast path (`6.78 ms → 0.35 ms`, **19.2× faster**, bit-for-bit verified across 50 random seeds with `max |dp| = 0.0`).
   - `update_inference_inputs()` gathers accepted hidden states directly via `retrieve_indices[best_candidate, :accept_length + 1]` without allocating `[1, leaf_num, max_depth, H]`.
2. **Opt 2 — Fast `bool` `tree_mask` & Zero-Sync `masked_fill_` (`eagle/model/cnets.py`, `modeling_{qwen3,llama,qwen2,qwen3_moe}_kv.py`)**:
   - Builds the tree attention mask as a compact NumPy `bool` array (`4×` smaller H2D transfer, `~5×` faster at `T ≥ 127`).
   - Replaces `combined_attention_mask[...][tree_mask == 0] = combined_attention_mask.min()` (which caused an implicit GPU→CPU sync per forward) with `.masked_fill_(tree_mask == 0, torch.finfo(...).min)` across all 4 KV target architectures (`Qwen3`, `Llama`, `Qwen2`, `Qwen3-MoE`).
3. **Opt 3 — Static-KV CUDA-Graphed Draft Engine (`eagle/model/cnets.py`, `ea_model.py`, `rl/rl_joint.py`)**:
   - Adds `Model.enable_draft_graph(widths, kv_buckets=(640, 1280, 2304))` using static `k_buf, v_buf` + `bool` mask + `F.scaled_dot_product_attention(..., enable_gqa=True)` captured in CUDA Graphs per `(width, kv_bucket)` with automatic eager fallback. Cuts draft-layer latency `~4×` (`~2.2 ms → ~0.52 ms` per layer).
   - Enabled inside both evaluation (`EaModel`) and `SpeculativeDecodingEnv` (`rl/rl_joint.py`), so RL optimizes directly against the fast runtime.
4. **RL Co-Design & Ablation Controls (`rl/rl_joint.py`, `ea_model.py`, `eagle/evaluation/gen_ea_answer_qwen3.py`)**:
   - Dynamic `size_top_n` inference from checkpoint dimensions (backward-compatible with 200-slot checkpoints and supports 255/256-slot v2 checkpoints).
   - Training with expanded tree action space (`--max_depth 12 --beam_width 24 --total_tokens 256 --width_map 0 8 12 16 20 24 30 --size_map 63 95 127 159 191 255`), `--reward_mode smdp`, `--rich_width_obs`, and DDD warmstart (`--warmstart_ddd_steps 5000 --freeze_width_steps 20000`) on `mix600` (549 train / 50 val).
   - Added `--fast_sys` and `--no_draft_graph` flags to `gen_ea_answer_qwen3.py` for clean fairness (`DDD + System Opt`) and component ablations.

### 3.2 Qwen3-8B Full Results & Ablations (80q × 3 Benchmarks, GH200)

Base model: `Qwen/Qwen3-8B`, Drafter: `AngelSlim/Qwen3-8B_eagle3`. Vanilla autoregressive baselines (`T=0`): MT-Bench `26.71 tok/s`, HumanEval `26.91 tok/s`, GSM8K `25.73 tok/s`.

#### `T = 0.0` (Fairness & Component Ablation)

| Method | MT-Bench (`tok/s` / Spd / AL / `ms/c`) | HumanEval (`tok/s` / Spd / AL / `ms/c`) | GSM8K (`tok/s` / Spd / AL / `ms/c`) | **3-Bench Mean** | **vs. EAGLE-3** | **vs. DDD** | **vs. DDD+SysOpt** |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAGLE-3 | 74.25 / 2.78× / 4.29 / 57.8ms | 91.74 / 3.41× / 5.27 / 57.5ms | 92.78 / 3.61× / 5.17 / 55.7ms | **3.26×** (AL 4.91) | — | −6.0% | −16.5% |
| DDD | 78.48 / 2.94× / 4.19 / 53.4ms | 101.15 / 3.76× / 5.05 / 49.9ms | 95.70 / 3.72× / 5.00 / 52.2ms | **3.47×** (AL 4.75) | +6.4% | — | −11.1% |
| DDD + System Opt *(Opt1+2+3)* | 89.40 / 3.35× / 4.20 / 46.9ms | 115.23 / 4.28× / 5.04 / 43.8ms | 105.14 / 4.09× / 5.00 / 47.6ms | **3.91×** (AL 4.75) | +19.7% | +12.5% | — |
| Ours v2 *(Eager, no SysOpt)* | 81.33 / 3.04× / 5.02 / 61.7ms | 95.01 / 3.53× / 6.00 / 63.2ms | 96.52 / 3.75× / 6.00 / 62.2ms | **3.44×** (AL 5.68) | +5.5% | −0.9% | −11.9% |
| Ours v2 *(+PG+Opt1+2, no DG)* | 87.79 / 3.29× / 5.02 / 57.2ms | 109.58 / 4.07× / 6.00 / 54.8ms | 100.47 / 3.90× / 6.00 / 59.7ms | **3.75×** (AL 5.68) | +15.1% | +8.4% | −3.8% |
| **Ours v2 (Full: RL + Opt1+2+3)** | **104.75 / 3.92× / 5.00 / 47.8ms** | **127.13 / 4.72× / 6.02 / 47.3ms** | **117.14 / 4.55× / 6.00 / 51.2ms** | **4.40×** (AL **5.67**) | **+35.3%** | **+27.2%** | **+13.0%** |

#### `T = 1.0` (Zero-Shot Generalization from `T=0` Policy)

| Method (`T = 1.0`) | MT-Bench (`tok/s` / Spd / AL / `ms/c`) | HumanEval (`tok/s` / Spd / AL / `ms/c`) | GSM8K (`tok/s` / Spd / AL / `ms/c`) | **3-Bench Mean** | **vs. EAGLE-3** | **vs. DDD** | **vs. DDD+SysOpt** |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAGLE-3 | 71.37 / 2.67× / 4.14 / 58.0ms | 87.94 / 3.27× / 5.13 / 58.3ms | 82.17 / 3.19× / 4.96 / 60.4ms | **3.04×** (AL 4.74) | — | −2.7% | −17.7% |
| DDD | 74.47 / 2.79× / 4.04 / 54.2ms | 89.30 / 3.32× / 4.94 / 55.3ms | 84.53 / 3.29× / 4.83 / 57.1ms | **3.13×** (AL 4.60) | +2.8% | — | −15.4% |
| DDD + System Opt *(Opt1+2+3)* | 87.37 / 3.27× / 3.99 / 45.6ms | 107.40 / 3.99× / 4.96 / 46.2ms | 98.67 / 3.84× / 4.83 / 48.9ms | **3.70×** (AL 4.59) | +21.5% | +18.2% | — |
| **Ours v2 (Full: RL + Opt1+2+3)** | **95.93 / 3.59× / 4.72 / 49.2ms** | **119.34 / 4.44× / 5.88 / 49.3ms** | **107.07 / 4.16× / 5.83 / 54.4ms** | **4.06×** (AL **5.47**) | **+33.5%** | **+29.7%** | **+9.8%** |

### 3.3 Key Conclusions
- **End-to-end speedup**: On Qwen3-8B, Ours v2 achieves **`4.40×`** mean speedup at `T=0` (**`+35.3%`** over EAGLE-3, **`+27.2%`** over DDD) and **`4.06×`** at `T=1.0` (**`+33.5%`** over EAGLE-3, **`+29.7%`** over DDD).
- **Pure RL co-design gain under identical system optimizations**: Giving DDD the exact same Opt1+2+3 stack lifts DDD from `3.47× → 3.91×` (`T=0`) and `3.13× → 3.70×` (`T=1.0`), yet Ours v2 still beats `DDD + System Opt` by **`+13.0%`** at `T=0` (`+17.2%` MT-Bench, `+10.3%` HumanEval, `+11.4%` GSM8K) and **`+9.8%`** at `T=1.0` (`+9.8%` / `+11.1%` / `+8.5%`).
- **Why co-design matters**: Cheap CUDA-graphed draft steps (`~0.52 ms/layer`) shift the optimal Pareto frontier toward much deeper/wider trees (`AL 4.75 → 5.67`, `+0.92` tokens/cycle). Heuristic small-tree baselines (`DDD`) cannot exploit this new cost curve, while the RL policy trained inside the fast runtime adapts its depth, width, and verify budget jointly.

---

## 4. Earlier T=0 Benchmark Summary (H100 80GB, Pre-v2 Runtime)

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

## 5. Repository Structure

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
