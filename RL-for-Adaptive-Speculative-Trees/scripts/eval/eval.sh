#!/bin/bash
# Evaluate a trained joint width/size policy (or the fixed-tree EAGLE baseline) on MT-Bench, GSM8K and HumanEval,
# at temperature 0 and at temperature 1 for several seeds. Run from the repository root.
#
#   bash scripts/eval/eval.sh <family> <base_model> <drafter> <policy.zip|none> <tag> [seeds] [gpu]
#
#   family    llama3chat | qwen3 | vicuna   (selects eagle/evaluation/gen_ea_answer_<family>.py)
#   policy    path to a checkpoint saved by rl/rl_joint.py, "none" for the fixed EAGLE tree
#             (depth 8, top-k 10, 60 tokens), or "ddd" for Dynamic Depth Decoding (arXiv 2409.00142)
#   tag       answers go to results/<bench>/<tag>_t0.jsonl and results/<bench>/<tag>_t1_s<seed>.jsonl
#   seeds     T=1 seeds, default "0 1 2 3 4" (use "" for T=0 only)
#   gpu       CUDA device, default 0
#
# EVAL_ARGS is passed to the generator (e.g. "--no-system" for DeepSeek-R1 distills).
# Policies trained with non-default action sets: set WIDTH_MAP / SIZE_MAP, e.g.
#   WIDTH_MAP="0 10 20 30 40 50" SIZE_MAP="25 50 75 100 125 150 175 200" bash scripts/eval/eval.sh ...
#
# Example:
#   bash scripts/eval/eval.sh qwen3 Qwen/Qwen3-8B AngelSlim/Qwen3-8B_eagle3 \
#        checkpoints/qwen3_8b_joint/ppo_speculative_decoder_controller_step_240000.zip qwen3_8b_joint
set -e
source scripts/hpc/resume.sh
FAMILY=$1; BASE=$2; DRAFT=$3; POLICY=$4; TAG=$5; SEEDS=${6-"0 1 2 3 4"}; GPU=${7:-0}
if [ "$POLICY" = none ]; then
    TREE="--depth 8 --top-k 10 --total-token 60"
elif [ "$POLICY" = ddd ]; then  # Dynamic Depth Decoding baseline
    TREE="--depth 10 --top-k 10 --total-token 60 --ddd"
else
    TREE="--depth 10 --top-k 10 --total-token 200 --use_dyn_joint --joint_model $POLICY ${WIDTH_MAP:+--width_map $WIDTH_MAP} ${SIZE_MAP:+--size_map $SIZE_MAP}"
fi
run() {  # bench temperature seed answer_file
    [ -s "$4" ] && { echo "skip $4"; return; }
    mkdir -p "$(dirname "$4")"
    CUDA_VISIBLE_DEVICES=$GPU ${PY:-python} -m eagle.evaluation.gen_ea_answer_$FAMILY --bench-name $1 \
        --temperature $2 --seed $3 --num-choices 1 --base-model-path $BASE --ea-model-path $DRAFT $TREE \
        $EVAL_ARGS $(qbegin $4.tmp $1) --answer-file $4.tmp && mv $4.tmp $4
}
for b in mt_bench gsm8k humaneval; do
    run $b 0 0 results/$b/${TAG}_t0.jsonl
    for s in $SEEDS; do run $b 1.0 $s results/$b/${TAG}_t1_s$s.jsonl; done
done
