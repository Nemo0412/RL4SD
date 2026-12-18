#!/bin/bash
# Submit training + evaluation (and the EAGLE-3 / vanilla baselines) for each model on H100s.
# Run from the repository root.
#
#   bash scripts/hpc/submit.sh [name ...]      # default: all models below
#   JOBS="train" bash scripts/hpc/submit.sh q14b   # only the training job ("train", "base" or "train base")
set -e
ACCOUNT=${ACCOUNT:-torch_pr_674_tandon_advanced}
PARTITION=${PARTITION:-h100_tandon}

# name | family | target | drafter | GPUs | training job time limit | extra rl_joint args
# Default extra args use the selected HP: --ent_coef 0.01 --lr 3e-4 (override per-row if needed).
MODELS="
llama31_8b|llama3chat|meta-llama/Llama-3.1-8B-Instruct|yuhuili/EAGLE3-LLaMA3.1-Instruct-8B|1|1-12:00:00|--ent_coef 0.01 --lr 3e-4
q8b|qwen3|Qwen/Qwen3-8B|AngelSlim/Qwen3-8B_eagle3|1|1-12:00:00|--ent_coef 0.01 --lr 3e-4
q8_06b|qwen3|Qwen/Qwen3-8B|Qwen/Qwen3-0.6B|1|1-12:00:00|
vicuna13b|vicuna|lmsys/vicuna-13b-v1.3|yuhuili/EAGLE3-Vicuna1.3-13B|1|2-00:00:00|--ent_coef 0.01 --lr 3e-4
q14b|qwen3|Qwen/Qwen3-14B|AngelSlim/Qwen3-14B_eagle3|1|2-00:00:00|--ent_coef 0.01 --lr 3e-4
dsr1_8b|llama3chat|deepseek-ai/DeepSeek-R1-Distill-Llama-8B|yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B|1|1-12:00:00|--ent_coef 0.01 --lr 3e-4
q30a3b|qwen3|Qwen/Qwen3-30B-A3B|AngelSlim/Qwen3-a3B_eagle3|1|3-00:00:00|--ent_coef 0.01 --lr 3e-4
q32b|qwen3|Qwen/Qwen3-32B|AngelSlim/Qwen3-32B_eagle3|1|3-00:00:00|--ent_coef 0.01 --lr 3e-4
gptoss20b|gptoss|openai/gpt-oss-20b|./models/gpt-oss-20b-speculator.eagle3-mg|1|2-00:00:00|--ent_coef 0.01 --lr 3e-4 --torch_dtype bfloat16 --no_reasoning
l33_70b|llama3chat|meta-llama/Llama-3.3-70B-Instruct|yuhuili/EAGLE3-LLaMA3.3-Instruct-70B|2|5-00:00:00|--device_map auto --ent_coef 0.01 --lr 3e-4
"
mkdir -p logs
want=" $* "
echo "$MODELS" | while IFS='|' read -r name family base draft gpus time extra; do
    [ -z "$name" ] && continue
    [ -n "$*" ] && [[ "$want" != *" $name "* ]] && continue
    common="--account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:$gpus --cpus-per-task=$((8 * gpus))
            --mem=$((96 * gpus))G --chdir=$PWD"
    for job in ${JOBS:-train base}; do
        if [ $job = train ]; then
            sbatch $common --time=$time -J rl_$name -o logs/train_${name}_%j.out \
                --wrap "bash scripts/hpc/train_select_eval.sh $name $family $base $draft $extra"
        else
            sbatch $common --time=1-00:00:00 -J base_$name -o logs/base_${name}_%j.out \
                --wrap "bash scripts/hpc/baselines.sh $name $family $base $draft"
        fi
    done
done
