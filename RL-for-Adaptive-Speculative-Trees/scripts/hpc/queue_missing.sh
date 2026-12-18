#!/bin/bash
# Queue the unfinished models from the RL4SD model list (best HP: ent 0.01, lr 3e-4, 260k steps).
#   bash scripts/hpc/queue_missing.sh
#
# Ready now: llama31_8b, q8b (EAGLE-3), q30a3b  → train + eagle3/vanilla + DDD
# GPT-OSS: download+convert first, then train/base/ddd (depends on prep job)
# Gemma-4-31B: skipped (Gemma4Assistant ≠ EAGLE-3; needs a port)
set -e
cd "$(dirname "$0")/../.."
ACCOUNT=${ACCOUNT:-torch_pr_674_tandon_advanced}
PARTITION=${PARTITION:-h100_tandon}
ACC="--account=$ACCOUNT --partition=$PARTITION"
G1="$ACC --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G --chdir=$PWD"
HP="--ent_coef 0.01 --lr 3e-4"
STEPS=${TOTAL_TIMESTEPS:-260000}
mkdir -p logs models

submit_triple() {  # name family base draft time
  local n=$1 f=$2 b=$3 d=$4 t=${5:-1-12:00:00}
  sbatch $G1 --time=$t -J rl_$n -o logs/train_${n}_%j.out \
    --wrap "TOTAL_TIMESTEPS=$STEPS bash scripts/hpc/train_select_eval.sh $n $f $b $d $HP"
  sbatch $G1 --time=12:00:00 -J base_$n -o logs/base_${n}_%j.out \
    --wrap "bash scripts/hpc/baselines.sh $n $f $b $d"
  sbatch $G1 --time=12:00:00 -J ddd_$n -o logs/ddd_${n}_%j.out \
    --wrap "source scripts/hpc/env.sh; SEEDS='' bash scripts/eval/eval.sh $f $b $d ddd ${n}_ddd ''"
}

echo "=== queue ready models (llama31_8b, q8b, q30a3b) ==="
submit_triple llama31_8b llama3chat meta-llama/Llama-3.1-8B-Instruct yuhuili/EAGLE3-LLaMA3.1-Instruct-8B 1-12:00:00
submit_triple q8b        qwen3      Qwen/Qwen3-8B                     AngelSlim/Qwen3-8B_eagle3              1-12:00:00
submit_triple q30a3b     qwen3      Qwen/Qwen3-30B-A3B                AngelSlim/Qwen3-a3B_eagle3             3-00:00:00

echo "=== GPT-OSS prep (download + convert) then train/base/ddd ==="
PREP=$(sbatch --parsable $ACC --partition=$PARTITION --cpus-per-task=4 --mem=64G --time=4:00:00 \
  --chdir=$PWD -J gptoss_prep -o logs/gptoss_prep_%j.out --wrap '
set -e
source scripts/hpc/env.sh || true
export HF_HUB_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=1
PY=${PY:-/scratch/ll5914/conda_envs/rl4sd/bin/python}
# Prefer a newer transformers env if present (needed later for train; download works with either).
for c in /scratch/ll5914/conda_envs/ouro_tf455/bin/python /scratch/ll5914/conda_envs/rl4sd/bin/python; do
  [ -x "$c" ] && PY=$c && break
done
echo "PY=$PY"
$PY - <<PY
from huggingface_hub import snapshot_download
import os
os.environ["HF_HOME"]="/scratch/ll5914/huggingface"
tok=open("/home/ll5914/.hf_token").read().strip()
for mid in ["openai/gpt-oss-20b","RedHatAI/gpt-oss-20b-speculator.eagle3"]:
    print("downloading", mid, flush=True)
    snapshot_download(mid, token=tok)
    print("done", mid, flush=True)
PY
# resolve snapshot dirs
base=$(ls -d /scratch/ll5914/huggingface/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
src=$(ls -d /scratch/ll5914/huggingface/hub/models--RedHatAI--gpt-oss-20b-speculator.eagle3/snapshots/* | head -1)
out=$PWD/models/gpt-oss-20b-speculator.eagle3-mg
if [ ! -f "$out/model.safetensors" ] && [ ! -f "$out/pytorch_model.bin" ]; then
  $PY -m eagle.convert_speculators_eagle3 --src "$src" --base "$base" --out "$out"
fi
ls -la "$out"
echo "GPTOSS_PREP_DONE $(date)"
')
echo "gptoss_prep=$PREP"

# GPT-OSS train needs transformers>=4.55 (ouro_tf455 or gemma4-like). Override PY in the job.
GPTOSS_ENV='export PY=/scratch/ll5914/conda_envs/ouro_tf455/bin/python; export HF_HUB_OFFLINE=0; source scripts/hpc/env.sh; export PY=/scratch/ll5914/conda_envs/ouro_tf455/bin/python; export HF_HUB_OFFLINE=0'
sbatch $G1 --dependency=afterok:$PREP --time=2-00:00:00 -J rl_gptoss20b -o logs/train_gptoss20b_%j.out \
  --wrap "$GPTOSS_ENV; TOTAL_TIMESTEPS=$STEPS bash scripts/hpc/train_select_eval.sh gptoss20b gptoss openai/gpt-oss-20b ./models/gpt-oss-20b-speculator.eagle3-mg $HP --torch_dtype bfloat16 --no_reasoning"
sbatch $G1 --dependency=afterok:$PREP --time=12:00:00 -J base_gptoss20b -o logs/base_gptoss20b_%j.out \
  --wrap "$GPTOSS_ENV; bash scripts/hpc/baselines.sh gptoss20b gptoss openai/gpt-oss-20b ./models/gpt-oss-20b-speculator.eagle3-mg"
sbatch $G1 --dependency=afterok:$PREP --time=12:00:00 -J ddd_gptoss20b -o logs/ddd_gptoss20b_%j.out \
  --wrap "$GPTOSS_ENV; SEEDS='' bash scripts/eval/eval.sh gptoss openai/gpt-oss-20b ./models/gpt-oss-20b-speculator.eagle3-mg ddd gptoss20b_ddd ''"

echo "=== Gemma-4-31B SKIPPED (needs architecture port; weights already on disk) ==="
echo "QUEUED $(date)"
squeue -u ll5914 -o '%.10i %.28j %.8T %.14R' | head -40
