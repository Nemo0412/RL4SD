# RL for Adaptive Draft-Tree Construction

This repository takes a **cooperative multi-agent reinforcement-learning** approach to shaping the draft tree of
EAGLE-style speculative decoding on the fly. Two agents work together in every draft-and-verify cycle, each owning one
kind of decision:

- **Width agent** – before each draft layer, how many of the current candidates to expand (10, 20, …, 100) or whether to
  stop drafting. This controls the depth and breadth of the draft tree.
- **Size agent** – after drafting, how many of the tree's tokens to send to the target model for verification
  (25, 50, 60, 75, 100, 125, 150, 175 or 200).

The agents are trained together with **MAPPO-style CTDE** (centralised training,
decentralised execution): a width actor and a size actor, each a separate network that sees only its own observation,
and a centralised critic, used only during training, that sees both observations. The agents act in turns within each
cycle (one width decision per draft layer, then one size decision) and share one reward, the measured throughput of the
cycle. Training uses `MaskablePPO` with the MAPPO details: per-agent advantage normalisation and value normalisation.
The agents learn to spend drafting and verification effort where it pays off: for example, stopping early when the best draft path
becomes unlikely, branching wider when the drafter is uncertain, and verifying fewer tokens on long, confident chains.
Speculative decoding stays lossless: the agents only change the tree, never the accepted text. A trained checkpoint
holds both agents (and the training-only critic); at inference each agent acts on its own observation.

Both agents are pipelined with drafting so that their latency stays mostly hidden. At inference, each width decision is
launched one draft layer ahead, while the current layer is still running on the GPU, and both actors run as CUDA graphs.
Training is set up to mimic evaluation as faithfully as possible. It uses the same one-layer-ahead decision timing, and its
reward times the GPU work that pipelined inference performs, including the agents' own decisions, run through the same
CUDA graphs (see [Pipelining](#pipelining)).

## Repository layout

```
rl/
  rl_joint.py            two-agent (width + size) environment, MAPPO-style CTDE training (main method)
  rl_width.py            width-only variant (stop / 10 / 50)
  rl_total.py            single-agent baseline: size only (fixed depth sampled per episode)
  check_env_timing.py    checks the environment's per-cycle time against real inference
eagle/
  model/
    ea_model.py          EaModel: target model + drafter + agent hooks (eagenerate)
    cnets.py             EAGLE-3 draft head and tree drafting (topK_genrate)
    standalone_draft.py  a small causal LM (e.g. Qwen3-0.6B) used as the drafter
    modeling_*_kv.py     target models with the EAGLE KV cache (Llama, Qwen2/3, Qwen3-MoE, GPT-OSS, Mixtral)
    kv_cache.py, utils.py
  evaluation/
    gen_ea_answer_<family>.py      speculative decoding on a benchmark (llama3chat, qwen3, vicuna, ...)
    gen_baseline_answer_<family>.py  plain autoregressive decoding (vanilla baseline)
    policy_overhead.py   wall-clock cost of the agents themselves
    speed.py             example speedup / acceptance-length summary
  convert_speculators_eagle3.py   converts vLLM "speculators" EAGLE-3 drafters to this repo's format
  data/                  benchmark questions and ShareGPT training prompts
scripts/
  train/                 one training script per model / drafter
  eval/eval.sh           evaluate trained agents (or the fixed tree) at T=0 and T=1
  train_select_eval_qwen3_8b_draft06b.sh   end-to-end example: train -> select -> evaluate
```

## Installation

```bash
pip install -r requirements.txt     # torch 2.6, transformers 4.53, stable-baselines3, sb3-contrib, wandb, ...
```

GPT-OSS needs a separate environment, because its MXFP4 kernels require torch 2.8 (Triton 3.4) and transformers
≥ 4.55: start from the same requirements and install `torch==2.8.0`, `transformers==4.57.1`, `kernels` and
`accelerate>=1.10`. Training logs to Weights & Biases (`wandb login`).

Model arguments everywhere are Hugging Face Hub ids (e.g. `Qwen/Qwen3-8B`) or local directories.

## Supported targets and drafters

| Target | Drafter | Training script |
|---|---|---|
| Llama 3.1 8B Instruct | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | `scripts/train/train_joint.sh` |
| Vicuna 13B v1.3 | `yuhuili/EAGLE3-Vicuna1.3-13B` | `scripts/train/train_joint_vicuna13b.sh` (`_d12`: depth 12) |
| Qwen3 8B | `AngelSlim/Qwen3-8B_eagle3` | `scripts/train/train_joint_qwen3_8b.sh` |
| Qwen3 8B | `Qwen/Qwen3-0.6B` (standalone drafter) | `scripts/train/train_joint_qwen3_8b_draft06b.sh` |
| Qwen3-30B-A3B (MoE, 2 GPUs) | `AngelSlim/Qwen3-a3B_eagle3` | `scripts/train/train_joint_qwen3_30b_a3b.sh` |
| GPT-OSS-20B (MXFP4) | `RedHatAI/gpt-oss-20b-speculator.eagle3` (converted) | `scripts/train/train_joint_gpt_oss_20b.sh` |

Drafter types:

- **EAGLE-3 heads** (most rows). Heads with an explicit `head_dim` and the vLLM `speculators` variants
  (`norm_before_residual`, `norm_before_fc`) are supported.
- **Standalone small LMs**: if the drafter directory holds an ordinary causal LM with the target's tokenizer, it
  drafts over the full vocabulary with all its layers (`eagle/model/standalone_draft.py`). Drafting is much more
  expensive than with an EAGLE head, so the agents' decisions matter more.
- **`speculators` checkpoints** must be converted once:
  ```bash
  python -m eagle.convert_speculators_eagle3 --src <RedHatAI/gpt-oss-20b-speculator.eagle3 dir> \
      --base <openai/gpt-oss-20b dir> --out ./models/gpt-oss-20b-speculator.eagle3-mg
  ```

## Pipelining

The agents run inside the drafting loop, so their latency is hidden as much as possible, and training is set up to
match how the agents run at inference.

**Evaluation / inference** (`cnets.topK_genrate`, agent wrappers in `eagle/model/ea_model.py`):
- **One-layer-ahead width decisions.** The width for draft layer *i+1* is launched from layer *i*'s scores while layer
  *i*'s draft forward is still queued on the GPU. Its result is read only when layer *i+1* starts, so the host waits only
  for work that was already queued and the width agent overlaps with drafting.
- **CUDA graphs.** Each actor (normalise → MLP → argmax) is captured as a CUDA graph and replayed per decision. The width
  observation can also be built inside the graph from the layer's raw scores (`launch_scores`). Actions come back through
  non-blocking copies into pinned host memory.
- The size actor runs once per cycle, through its own graph, after drafting.

**Training** (`rl/rl_joint.py`):
- **Same decision timing.** The environment uses the same one-layer-ahead semantics: each width step expands a layer
  with the width chosen at the previous width step, and the action picks the next layer's width, or stop.
- **Reward timing matches pipelined inference.** A cycle's time is the sum of CUDA-event intervals around the GPU work
  that inference also performs. The environment's own host syncs and observation building between steps, which would
  serialise layers that inference overlaps, are not counted.
- **The agents' decision cost is charged.** Inside the timed regions the environment makes the same decisions inference
  makes at the same points, through graphed copies of the live actors. Each width step reads back the pending width and
  launches the next one with the fused in-graph observation (`launch_scores`), and the size step builds the size observation
  and runs the size actor. These decisions are made only for their cost: the action applied is still the one PPO sampled.
  Their cost doesn't depend on the weights, so the graphs are captured once. Disable with `--no_decision_cost`.
- **Same stopping rules as evaluation.** Episodes end like `eagenerate` at evaluation: more than 512 new tokens, more
  than 2048 − total_tokens − 10 tokens in total, EOS, or `<|eot_id|>` for Llama-3 only.
- **Validation uses the real pipelined path.** The checkpoint-selection metric `val/tokens_per_s_raw` is measured with
  the same graphed, one-layer-ahead, fused inference used in evaluation, with evaluation's generation limits.

For ablations, `--no_pipeline` (in `rl/rl_joint.py` and the evaluation scripts) turns the one-layer-ahead overlap off:
each width is decided from the current layer's scores and waited on before that layer is expanded, in training,
validation and evaluation. A policy trained with it must be evaluated with it.

To measure the agents' remaining overhead, run `python -m eagle.evaluation.policy_overhead --joint_model <ckpt.zip>`.
It compares generation with the real agents against replaying their recorded actions, with and without the fused path.

## Training

Run every script from the repository root. Each training script sets the GPU, the models and the hyperparameters,
then calls `rl/rl_joint.py`:

```bash
bash scripts/train/train_joint_qwen3_8b.sh
```

Training prompts come from `eagle/data/<dataset_train>/question.jsonl` (ShareGPT; the first user turn, formatted
with the target's chat template). Prompts longer than 1748 tokens are dropped and `--n_val` prompts (50 in the scripts)
are held out with a fixed seed for validation. Every `--eval_freq` steps the callback runs the current agents on the held-out prompts, logs
`val/tokens_per_s_raw` to wandb and saves `ppo_speculative_decoder_controller_step_<N>.zip` (+ `_vecnorm.pkl`)
in `--save_path`. With `--val_at_start`, validation also runs at step 0 with the default EAGLE-3 tree (depth 8, top-k
10, 60 tokens) as a reference, plus a check that a fixed policy asking for that tree through the agent path matches it.

Main `rl/rl_joint.py` options (defaults in the scripts are the ones used for all models):

| Option | Meaning |
|---|---|
| `--base_model_path`, `--ea_model_path` | target model and drafter |
| `--total_timesteps`, `--n_steps`, `--batch_size`, `--n_epochs`, `--lr`, `--ent_coef`, `--clip_range`, `--vf_coef` | PPO (scripts: 500k steps, 2048, 256, 10, 1e-4, 0.05, 0.1, 1) |
| `--width_pi_arch`, `--size_pi_arch`, `--vf_arch` | MLP sizes of the width head, size head and critic |
| `--max_depth`, `--beam_width` | maximum number of draft layers; candidates per expanded node |
| `--dataset_train` | training prompts in `eagle/data/` (scripts: `sharegpt500`) |
| `--n_val` | prompts held out for validation (default 32; scripts: 50) |
| `--eval_freq` | validation / checkpoint interval (scripts: 20k steps) |
| `--device_map auto` | shard a large target across the visible GPUs (e.g. `CUDA_VISIBLE_DEVICES=1,3`) |
| `--torch_dtype` | `float16` (default) or `bfloat16` (GPT-OSS) |
| `--no_reasoning` | GPT-OSS: prefill an empty analysis message so the model answers directly |
| `--width_map`, `--size_map` | action sets (default widths 0, 10, …, 100; sizes 25, 50, 60, 75, …, 200) |
| `--no_decision_cost` | don't charge the agents' decision cost in the reward (on by default) |
| `--no_pipeline` | sequential width decisions instead of one layer ahead (ablation; see [Pipelining](#pipelining)) |
| `--val_at_start` | also validate at step 0 with the default EAGLE-3 tree and log it to wandb (off by default; on in the scripts) |

The reward is measured wall-clock throughput, so give each training run a GPU of its own.

### Selecting a checkpoint

Use the checkpoint with the highest `val/tokens_per_s_raw`. wandb logs validation a few steps after the
checkpoint step, so round the wandb step to the nearest multiple of `--eval_freq`. The selection code is in
`scripts/train_select_eval_qwen3_8b_draft06b.sh` (needs `WANDB_ENTITY`).

## Evaluation

```bash
bash scripts/eval/eval.sh <family> <base_model> <drafter> <policy.zip|none> <tag> [seeds] [gpu]

# trained agents, T=0 plus T=1 with seeds 0-4
bash scripts/eval/eval.sh qwen3 Qwen/Qwen3-8B AngelSlim/Qwen3-8B_eagle3 \
    checkpoints/qwen3_8b_joint/ppo_speculative_decoder_controller_step_240000.zip qwen3_8b_joint
# the fixed EAGLE tree (depth 8, top-k 10, 60 tokens) as the baseline
bash scripts/eval/eval.sh qwen3 Qwen/Qwen3-8B AngelSlim/Qwen3-8B_eagle3 none qwen3_8b_eagle3
```

`family` is `llama3chat`, `qwen3`, `vicuna` or `gptoss`. Agents must be evaluated with the action sets they were trained with: the evaluation
scripts take `--width_map` / `--size_map`, and `eval.sh` reads them from `WIDTH_MAP` / `SIZE_MAP`. Answers are written to `results/<bench>/<tag>_t0.jsonl` and
`results/<bench>/<tag>_t1_s<seed>.jsonl` for MT-Bench (80 two-turn questions), GSM8K and HumanEval (80 each). A
vanilla baseline is produced with `python -m eagle.evaluation.gen_baseline_answer_<family> --bench-name <bench>
--base-model-path <model> --ea-model-path <drafter> --answer-file <file>`.
`scripts/train_select_eval_qwen3_8b_draft06b.sh` chains training, selection and evaluation.

The `gen_ea_answer_<family>.py` scripts (Llama-3, Qwen3, GPT-OSS) also take:
- `--no_pipeline` for policies trained with it.
- `--ablate V|W|D|VD` to switch agents off. Run it with `--total-token 60`. V is the size agent only. W is the width agent
  only. D is the width agent restricted to stop or 10. VD is the size agent plus that restricted width agent.
- `--log_actions <file.json>` to save the agents' decisions, and `--replay_actions <file.json>` to replay them without
  running the agents. At T=0 the replay builds the same trees, so comparing the two runs gives the agents' overhead on
  full benchmarks.

Each answer line holds, per question, `new_tokens`, `wall_time` (synchronized end-to-end time per turn, including the
agents), `idxs` (cycles − 1 per turn) and the agents'
choices per cycle (`dyn_tokens` = verification size, `dyn_depths`, `dyn_layer_ks` = width per draft layer). Speed and
acceptance length (tokens per draft-and-verify cycle):

```python
import json, numpy as np
def stats(path):
    rows = [json.loads(l)["choices"][0] for l in open(path)]
    tok_s = np.mean([sum(c["new_tokens"]) / sum(c["wall_time"]) for c in rows])
    al = sum(sum(c["new_tokens"]) for c in rows) / sum(i + 1 for c in rows for i in c["idxs"])
    return tok_s, al
agents, _ = stats("results/gsm8k/qwen3_8b_joint_t0.jsonl")
vanilla, _ = stats("results/gsm8k/qwen3_8b_vanilla.jsonl")
print("speedup", agents / vanilla)
```

## Other tools

- `python -m eagle.evaluation.policy_overhead --joint_model <ckpt.zip>` – wall-clock overhead of the agents
  (real vs. replayed actions on the same trees).
- `python -m rl.check_env_timing` – compares the training environment's per-cycle time with real inference.
- `analyze/policy_obs3.py` – records every width and size decision of a joint policy with the observation it
  was made on (T=0, first turns of MT-Bench, GSM8K and HumanEval), for analysing how the agents behave. It also checks
  that the recorded widths reproduce the trees actually built. `analyze/record_po3.sh` runs it for the
  pipelined and `--no_pipeline` policies of all three targets, and writes `analysis/data/po3_*`.
- `scripts/train/train_width.sh`, `train_size.sh` – single-agent baselines (width only, verification size only) for
  comparison.

## Data

`eagle/data/` contains the evaluation sets (`mt_bench`, `gsm8k`, `humaneval`, `alpaca`, `qa`, `sum`, `aime_2025`,
`gpqa_diamond`, `livecodebench`, `mixed`) and the ShareGPT training prompts `sharegpt500`: 500 random conversation starts (first user
turn) from ShareGPT_Vicuna_unfiltered, used for all targets (450 train / 50 validation). It is rebuilt with
`python eagle/data/make_sharegpt500.py`.

## Acknowledgements

Built on [EAGLE](https://github.com/SafeAILab/EAGLE) and [Learning to Draft](https://github.com/zhzihao/Learning-to-Draft).
