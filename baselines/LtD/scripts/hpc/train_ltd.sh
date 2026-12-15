#!/bin/bash
# Train one Learning-to-Draft policy. Run from the LtD repository root.
#   bash scripts/hpc/train_ltd.sh <size|depth> <base_model> <ea_model> <save_dir>
# Training prompts are sharegpt500, so mt_bench / gsm8k / humaneval stay held out.
set -e
KIND=$1; BASE=$2; DRAFT=$3; SAVE=$4
export PY=/scratch/ll5914/conda_envs/rl4sd/bin/python
export HF_HOME=/scratch/ll5914/huggingface
export HF_TOKEN="$(tr -d '\n' < /home/ll5914/.hf_token)"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export WANDB_DIR=$PWD/logs
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
mkdir -p "$SAVE" logs
echo "[$(date)] $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES kind=$KIND"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

common=(
    --base_model_path "$BASE"
    --ea_model_path "$DRAFT"
    --data_dir ./eagle/data
    --dataset_train sharegpt500
    --save_path "$SAVE"
    --total_timesteps 100000
    --batch_size 64
    --n_steps 128
    --lr 3e-4
    --vf_arch 1024 256
)

if [ "$KIND" = size ]; then
    final=$SAVE/ppo_speculative_decoder_controller_rebuttal.zip
    [ -s "$final" ] && { echo "SKIP size already saved"; exit 0; }
    $PY -m rl.rl_total "${common[@]}" --pi_arch 1024 256 2>&1 | stdbuf -oL tr '\r' '\n' | tee "$SAVE/train.log"
    [ -s "$final" ] || { echo "FAILED size $(date)"; exit 1; }
else
    final=$SAVE/ppo_speculative_decoder_controller_v1_single_action.zip
    [ -s "$final" ] && { echo "SKIP depth already saved"; exit 0; }
    $PY -m rl.rl_depth "${common[@]}" --pi_arch 1024 2>&1 | stdbuf -oL tr '\r' '\n' | tee "$SAVE/train.log"
    [ -s "$final" ] || { echo "FAILED depth $(date)"; exit 1; }
fi
echo "ALL_DONE $(date)"
