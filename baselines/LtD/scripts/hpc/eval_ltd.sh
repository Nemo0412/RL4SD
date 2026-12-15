#!/bin/bash
# Evaluate a trained Learning-to-Draft size+depth policy at T=0.
#   bash scripts/hpc/eval_ltd.sh <name> <family> <base> <draft> <size_zip> <depth_zip>
set -e
NAME=$1; FAMILY=$2; BASE=$3; DRAFT=$4; SIZE=$5; DEPTH=$6
export PY=/scratch/ll5914/conda_envs/rl4sd/bin/python
export HF_HOME=/scratch/ll5914/huggingface
export HF_TOKEN="$(tr -d '\n' < /home/ll5914/.hf_token)"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
mkdir -p logs results
echo "[$(date)] $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES eval=$NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for b in ${BENCHES:-mt_bench gsm8k humaneval}; do
    f=results/$b/${NAME}_ltd_t0.jsonl
    [ -s "$f" ] && { echo "skip $f"; continue; }
    mkdir -p "results/$b"
    $PY -m eagle.evaluation.gen_ea_answer_$FAMILY \
        --bench-name "$b" --temperature 0 --num-choices 1 \
        --base-model-path "$BASE" --ea-model-path "$DRAFT" \
        --depth 7 --top-k 10 --total-token 60 \
        --use_dyn_depth --use_dyn_token \
        --token_model "$SIZE" --depth_model "$DEPTH" \
        --answer-file "$f.tmp" > "$f.log" 2>&1 && mv "$f.tmp" "$f" || echo "FAILED eval $b"
done
echo "ALL_DONE $(date)"
