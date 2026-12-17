#!/bin/bash
# Stage-1 hyperparameter search for the joint width/size agents (TRAIN_ONLY: compare val tokens/s on the held-out
# sharegpt500 validation prompts; the MT-Bench/HumanEval/GSM8K test sets are never used for selection).
#
#   bash scripts/hpc/hp_search.sh [model ...]      # default: q14b vicuna13b
# Variants all start from the default recipe (lr 1e-4, ent 0.05, clip 0.1, n_steps 2048, batch 256, 10 epochs);
# the width actor's entropy stayed near uniform (2.1 vs ln 11 = 2.4), so entropy is the main axis.
set -e
ACCOUNT=${ACCOUNT:-torch_pr_674_tandon_advanced}
PARTITION=${PARTITION:-h100_tandon}
STEPS=${STEPS:-200000}
# tag | extra rl_joint args
VARIANTS_DEFAULT="
e01|--ent_coef 0.01
e003|--ent_coef 0.003
e0|--ent_coef 0.0
e01_lr3|--ent_coef 0.01 --lr 3e-4
e01_big|--ent_coef 0.01 --n_steps 4096 --batch_size 512
e01_clip2|--ent_coef 0.01 --clip_range 0.2
"
VARIANTS=${VARIANTS:-$VARIANTS_DEFAULT}   # override for later rounds: VARIANTS=$'tag|--args\n...' bash scripts/hpc/hp_search.sh q14b
# model | family | target | drafter
MODELS="
q14b|qwen3|Qwen/Qwen3-14B|AngelSlim/Qwen3-14B_eagle3
vicuna13b|vicuna|lmsys/vicuna-13b-v1.3|yuhuili/EAGLE3-Vicuna1.3-13B
q32b|qwen3|Qwen/Qwen3-32B|AngelSlim/Qwen3-32B_eagle3
dsr1_8b|llama3chat|deepseek-ai/DeepSeek-R1-Distill-Llama-8B|yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B
"
mkdir -p logs
want=" ${*:-q14b vicuna13b} "
echo "$MODELS" | while IFS='|' read -r m family base draft; do
    [ -z "$m" ] && continue
    [[ "$want" != *" $m "* ]] && continue
    echo "$VARIANTS" | while IFS='|' read -r tag extra; do
        [ -z "$tag" ] && continue
        name=hp2_${m}_${tag}
        sbatch --account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G \
            --chdir=$PWD --time=${TIME:-5:00:00} -J $name -o logs/${name}_%j.out \
            --wrap "TRAIN_ONLY=1 TOTAL_TIMESTEPS=$STEPS bash scripts/hpc/train_select_eval.sh $name $family $base $draft $extra"
    done
done
