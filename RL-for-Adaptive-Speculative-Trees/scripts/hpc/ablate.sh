#!/bin/bash
# Submit Policy Ablation (V / D / W / VD on full MT-Bench + GSM8K + HumanEval, T=0)
# and Pipeline/System Ablation (E / S / U / P / R / EAGLE3 on identical trees, T=0).
#
# Short walltime 1-GPU jobs on h100_tandon under torch_pr_111_tandon_advanced for fast backfill.
#   bash scripts/hpc/ablate.sh                  # default MODELS="dsr1_8b q14b q8b llama31_8b"
#   MODELS="q14b" KIND=pipe bash scripts/hpc/ablate.sh
cd "$(dirname "$0")/../.."
ACCOUNT=${ACCOUNT:-torch_pr_111_tandon_advanced}
PARTITION=${PARTITION:-h100_tandon}
MODELS=${MODELS:-"dsr1_8b q14b q8b llama31_8b"}
KIND=${KIND:-"all"}   # all | pipe | policy
NUM_Q=${NUM_Q:-40}

declare -A FAM=([q8b]=qwen3 [q14b]=qwen3 [q32b]=qwen3 [llama31_8b]=llama3chat [dsr1_8b]=llama3chat)
declare -A BASE=([q8b]=Qwen/Qwen3-8B [q14b]=Qwen/Qwen3-14B [q32b]=Qwen/Qwen3-32B [llama31_8b]=meta-llama/Llama-3.1-8B-Instruct [dsr1_8b]=deepseek-ai/DeepSeek-R1-Distill-Llama-8B)
declare -A DRAFT=([q8b]=AngelSlim/Qwen3-8B_eagle3 [q14b]=AngelSlim/Qwen3-14B_eagle3 [q32b]=AngelSlim/Qwen3-32B_eagle3 [llama31_8b]=yuhuili/EAGLE3-LLaMA3.1-Instruct-8B [dsr1_8b]=yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B)
declare -A CKPT=(
  [q8b]=checkpoints/q8b_joint/ppo_speculative_decoder_controller_step_200000.zip
  [q14b]=checkpoints/f1_q14b_joint/ppo_speculative_decoder_controller_step_260000.zip
  [q32b]=checkpoints/s3_q32b_data_joint/ppo_speculative_decoder_controller_step_260000.zip
  [llama31_8b]=checkpoints/llama31_8b_joint/ppo_speculative_decoder_controller_step_200000.zip
  [dsr1_8b]=checkpoints/f1_dsr1_8b_joint/ppo_speculative_decoder_controller_step_180000.zip
)
declare -A EXTRA=([dsr1_8b]="--no-system")

mkdir -p logs results/ablation

for m in $MODELS; do
  if [ "$KIND" = "all" ] || [ "$KIND" = "pipe" ]; then
    id=$(sbatch --parsable --account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
      --time=00:45:00 -J abl_pipe_$m -o logs/abl_pipe_${m}_%j.out \
      --wrap "source scripts/hpc/env.sh; PYTHONPATH=. \$PY analyze/ablate_pipeline.py \
        --family ${FAM[$m]} --base-model-path ${BASE[$m]} --ea-model-path ${DRAFT[$m]} \
        --joint-model ${CKPT[$m]} --num-questions $NUM_Q ${EXTRA[$m]} \
        --out results/ablation/${m}_pipeline.json")
    echo "abl_pipe_$m $id"
  fi

  if [ "$KIND" = "all" ] || [ "$KIND" = "policy" ]; then
    id=$(sbatch --parsable --account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
      --time=01:30:00 -J abl_pol_$m -o logs/abl_pol_${m}_%j.out \
      --wrap "source scripts/hpc/env.sh; source scripts/hpc/resume.sh; set -e
for ab in V D W VD; do
  depth=10; [ \"\$ab\" = V ] && depth=8
  for b in mt_bench gsm8k humaneval; do
    f=results/\$b/abl_${m}_\${ab}_t0.jsonl
    [ -s \"\$f\" ] && continue
    mkdir -p results/\$b
    \$PY -m eagle.evaluation.gen_ea_answer_${FAM[$m]} --bench-name \$b --temperature 0 --seed 0 --num-choices 1 \
      --base-model-path ${BASE[$m]} --ea-model-path ${DRAFT[$m]} \
      --depth \$depth --top-k 10 --total-token 60 --use_dyn_joint --joint_model ${CKPT[$m]} \
      --ablate \$ab ${EXTRA[$m]} \$(qbegin \$f.tmp \$b) --answer-file \$f.tmp > \$f.log 2>&1 && mv \$f.tmp \$f
  done
done
echo ALL_POLICY_ABLATIONS_DONE_$m \$(date)")
    echo "abl_pol_$m $id"
  fi
done
