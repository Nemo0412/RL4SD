#!/bin/bash
# Fixed EAGLE-3 tree (depth 8, top-k 10, 60 tokens) and vanilla autoregressive decoding at T=0 on
# mt_bench, gsm8k and humaneval. Run from the repository root.
#
#   bash scripts/hpc/baselines.sh <name> <family> <base_model> <drafter>
set -e
NAME=$1; FAMILY=$2; BASE=$3; DRAFT=$4
source scripts/hpc/env.sh
source scripts/hpc/resume.sh

for b in ${BENCHES:-mt_bench gsm8k humaneval}; do
    mkdir -p results/$b
    f=results/$b/${NAME}_eagle3_t0.jsonl
    [ -s $f ] || { $PY -m eagle.evaluation.gen_ea_answer_$FAMILY --bench-name $b --temperature 0 --seed 0 \
        --num-choices 1 --base-model-path $BASE --ea-model-path $DRAFT --depth 8 --top-k 10 --total-token 60 \
        $EVAL_ARGS $(qbegin $f.tmp $b) --answer-file $f.tmp > $f.log 2>&1 && mv $f.tmp $f || echo "FAILED eagle3 $b"; }
    f=results/$b/${NAME}_vanilla_t0.jsonl
    [ -s $f ] || { $PY -m eagle.evaluation.gen_baseline_answer_$FAMILY --bench-name $b --temperature 0 \
        --base-model-path $BASE --ea-model-path $DRAFT \
        $EVAL_ARGS $(qbegin $f.tmp $b) --answer-file $f.tmp > $f.log 2>&1 && mv $f.tmp $f || echo "FAILED vanilla $b"; }
done
echo "ALL_DONE $(date)"
