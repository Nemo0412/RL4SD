#!/bin/bash
# Pack round-4 variants in 2-GPU H100 pairs (--gres=gpu:h100:2) so they schedule much faster
# than 4-GPU whole-node jobs while still benefiting from 2-GPU TRES priority.
#   PAIRS: dl (ddd_ltd + ddd_ltd_std), b (smdp_rich + smdp_rich_tile), a (conv + smdp)
#   bash scripts/hpc/sweep4_packed.sh [ACCOUNT] [MODELS] [PAIRS]
cd "$(dirname "$0")/../.."
ACCOUNT=${1:-torch_pr_111_tandon_advanced}
MODELS=${2:-"q8b q32b"}
PAIRS=${3:-"dl b a"}
PARTITION=h100_tandon
RETRIES=${RETRIES:-3}; STEPS=${STEPS:-400000}
TILE_SIZES="31 63 95 127 159 191"
DDD_LTD_ARGS="--warmstart_ddd_steps 8000 --freeze_width_steps 40000 --freeze_size_after_width_steps 60000"
declare -A FAM=([q8b]=qwen3 [q14b]=qwen3 [q32b]=qwen3 [q30a3b]=qwen3 [llama31_8b]=llama3chat [dsr1_8b]=llama3chat [vicuna13b]=vicuna [gptoss20b]=gptoss)
declare -A BASE=([q8b]=Qwen/Qwen3-8B [q14b]=Qwen/Qwen3-14B [q32b]=Qwen/Qwen3-32B [q30a3b]=Qwen/Qwen3-30B-A3B [llama31_8b]=meta-llama/Llama-3.1-8B-Instruct [dsr1_8b]=deepseek-ai/DeepSeek-R1-Distill-Llama-8B [vicuna13b]=lmsys/vicuna-13b-v1.3 [gptoss20b]=openai/gpt-oss-20b)
declare -A DRAFT=([q8b]=AngelSlim/Qwen3-8B_eagle3 [q14b]=AngelSlim/Qwen3-14B_eagle3 [q32b]=AngelSlim/Qwen3-32B_eagle3 [q30a3b]=AngelSlim/Qwen3-a3B_eagle3 [llama31_8b]=yuhuili/EAGLE3-LLaMA3.1-Instruct-8B [dsr1_8b]=yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B [vicuna13b]=yuhuili/EAGLE3-Vicuna1.3-13B [gptoss20b]=./models/gpt-oss-20b-speculator.eagle3-mg)
declare -A TIME=([q8b]=03:30:00 [q32b]=04:30:00 [q14b]=04:00:00 [llama31_8b]=03:30:00 [dsr1_8b]=03:30:00 [vicuna13b]=03:30:00 [q30a3b]=04:30:00 [gptoss20b]=03:30:00)

for m in $MODELS; do
  B="source scripts/hpc/env.sh; export RESUME=1 TOTAL_TIMESTEPS=$STEPS;"
  COMMON="--dataset_train mix600 --clip_range 0.2 --lr 5e-4 --n_steps 1024 --ent_coef 0.01 --ent_coef_end 0.0"
  for pair in $PAIRS; do
    case $pair in
      dl)
        CMD="$B
CUDA_VISIBLE_DEVICES=0 EVAL_ARGS='--size_map $TILE_SIZES' bash scripts/hpc/train_select_eval.sh s4_${m}_ddd_ltd ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON --reward_mode smdp --rich_width_obs --size_map $TILE_SIZES $DDD_LTD_ARGS > logs/s4_${m}_ddd_ltd_\${SLURM_JOB_ID}.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 bash scripts/hpc/train_select_eval.sh s4_${m}_ddd_ltd_std ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON --reward_mode smdp --rich_width_obs $DDD_LTD_ARGS > logs/s4_${m}_ddd_ltd_std_\${SLURM_JOB_ID}.out 2>&1 &
wait" ;;
      b)
        CMD="$B
CUDA_VISIBLE_DEVICES=0 bash scripts/hpc/train_select_eval.sh s4_${m}_smdp_rich ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON --reward_mode smdp --rich_width_obs > logs/s4_${m}_smdp_rich_\${SLURM_JOB_ID}.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 EVAL_ARGS='--size_map $TILE_SIZES' bash scripts/hpc/train_select_eval.sh s4_${m}_smdp_rich_tile ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON --reward_mode smdp --rich_width_obs --size_map $TILE_SIZES > logs/s4_${m}_smdp_rich_tile_\${SLURM_JOB_ID}.out 2>&1 &
wait" ;;
      a)
        CMD="$B
CUDA_VISIBLE_DEVICES=0 bash scripts/hpc/train_select_eval.sh s4_${m}_conv ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON > logs/s4_${m}_conv_\${SLURM_JOB_ID}.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 bash scripts/hpc/train_select_eval.sh s4_${m}_smdp ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $COMMON --reward_mode smdp > logs/s4_${m}_smdp_\${SLURM_JOB_ID}.out 2>&1 &
wait" ;;
      *) echo "unknown pair $pair"; exit 1 ;;
    esac
    dep=""
    for i in $(seq 1 $RETRIES); do
      id=$(sbatch --parsable --account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:2 --cpus-per-task=16 --mem=160G \
        --time=${TIME[$m]} -J s4_${m}_2g_${pair}_r$i -o logs/s4_${m}_2g_${pair}_r${i}_%j.out $dep --wrap "$CMD")
      dep="--dependency=afterany:$id"; echo "s4_${m}_2g_${pair}_r$i $id"
    done
  done
done
