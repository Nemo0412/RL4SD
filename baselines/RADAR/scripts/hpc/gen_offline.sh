#!/bin/bash
# Generate RADAR offline acceptance-length data for 1000 ShareGPT prompts.
# Run from the RADAR repository root.
#   bash scripts/hpc/gen_offline.sh <vicuna|ds> <base_model> <ea_model> <save_dataset>
set -e
FAMILY=$1; BASE=$2; DRAFT=$3; SAVE=$4
export PY=/scratch/ll5914/conda_envs/rl4sd/bin/python
export HF_HOME=/scratch/ll5914/huggingface
export HF_TOKEN="$(tr -d '\n' < /home/ll5914/.hf_token)"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
mkdir -p output/shareGPT "$(dirname "$SAVE")" logs
echo "[$(date)] $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES family=$FAMILY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case $FAMILY in
    vicuna) MOD=eagle.data.generate.ge_data_vicuna_rb; MID=vicuna-13b ;;
    ds)     MOD=eagle.data.generate.ge_data_ds_rb;     MID=ds-r1-8b ;;
    *) echo "unknown family $FAMILY"; exit 1 ;;
esac

if [ -d "$SAVE" ] && [ -n "$(ls -A "$SAVE" 2>/dev/null)" ]; then
    echo "SKIP dataset already present at $SAVE"
    exit 0
fi

# Chunked + resumable: the dataset is only written at the end of a run, so a cancelled job used to lose everything.
CHUNK=${CHUNK:-250}; START=${START:-0}
for ((b=START; b<1000; b+=CHUNK)); do
    e=$((b+CHUNK)); [ $e -gt 1000 ] && e=1000; PART="${SAVE}_part${b}"
    if [ -d "$PART" ] && [ -n "$(ls -A "$PART" 2>/dev/null)" ]; then echo "SKIP chunk $b-$e (done)"; continue; fi
    $PY -m $MOD \
        --bench-name shareGPT \
        --question-begin $b \
        --question-end $e \
        --depth 7 \
        --top-k 10 \
        --total-token 60 \
        --temperature 1.0 \
        --num-gpus-per-model 1 \
        --num-gpus-total 1 \
        --base-model-path "$BASE" \
        --ea-model-path "$DRAFT" \
        --model-id "$MID" \
        --answer-file "output/shareGPT/${MID}-offline-${b}.jsonl" \
        --save-dataset "$PART"
done
$PY - <<PYEOF
import glob
from datasets import load_from_disk, concatenate_datasets, DatasetDict
parts = [load_from_disk(p) for p in sorted(glob.glob("${SAVE}_part*"), key=lambda x: int(x.rsplit("part", 1)[1]))]
DatasetDict({k: concatenate_datasets([d[k] for d in parts]) for k in ("train", "test")}).save_to_disk("$SAVE")
print("merged", len(parts), "chunks ->", "$SAVE")
PYEOF
echo "ALL_DONE $(date)"
