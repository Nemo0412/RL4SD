#!/bin/bash
# Round-4 improvement sweep on mix600, 400k steps, testing 4 cumulative improvements:
#   conv           aggressive PPO convergence (clip 0.2, lr 5e-4, n_steps 1024, ent_coef 0.01 -> 0.0)
#   smdp           conv + Dinkelbach / SMDP average-reward (AL+1) - v_bar*T targeting global tok/s
#   smdp_rich      smdp + 6 explicit exp(score) / DDD-threshold features in width_obs (109 dims)
#   smdp_rich_tile smdp_rich + H100 32-token tile-aligned verification sizes (31 63 95 127 159 191)
#   ddd_ltd_std    smdp_rich + Stage-0 DDD BC warmstart (8k) -> Stage-1 LtD size RL (40k) -> Stage-2 LtD width RL (60k) -> Stage-3 joint MAPPO
#   ddd_ltd        ddd_ltd_std + H100 32-token tile-aligned verification sizes (31 63 95 127 159 191)
#
#   bash scripts/hpc/sweep4.sh            (MODELS / VARIANTS / RETRIES / STEPS / ACCOUNT / TIME override defaults)
cd "$(dirname "$0")/../.."
ACCOUNT=${ACCOUNT:-torch_pr_111_tandon_advanced}; PARTITION=${PARTITION:-h100_tandon}; TIME=${TIME:-04:30:00}
GRES=${GRES:-gpu:1}; CPUS=${CPUS:-4}; MEM=${MEM:-64G}; TRAIN_ONLY=${TRAIN_ONLY:-}
RETRIES=${RETRIES:-3}; STEPS=${STEPS:-400000}
MODELS=${MODELS:-"q8b q32b"}
VARIANTS=${VARIANTS:-"conv smdp smdp_rich smdp_rich_tile"}
TILE_SIZES="31 63 95 127 159 191"
DDD_LTD_ARGS="--warmstart_ddd_steps 8000 --freeze_width_steps 40000 --freeze_size_after_width_steps 60000"
declare -A FAM=([q8b]=qwen3 [q14b]=qwen3 [q32b]=qwen3 [q30a3b]=qwen3 [llama31_8b]=llama3chat [dsr1_8b]=llama3chat [vicuna13b]=vicuna [gptoss20b]=gptoss)
declare -A BASE=([q8b]=Qwen/Qwen3-8B [q14b]=Qwen/Qwen3-14B [q32b]=Qwen/Qwen3-32B [q30a3b]=Qwen/Qwen3-30B-A3B [llama31_8b]=meta-llama/Llama-3.1-8B-Instruct [dsr1_8b]=deepseek-ai/DeepSeek-R1-Distill-Llama-8B [vicuna13b]=lmsys/vicuna-13b-v1.3 [gptoss20b]=openai/gpt-oss-20b)
declare -A DRAFT=([q8b]=AngelSlim/Qwen3-8B_eagle3 [q14b]=AngelSlim/Qwen3-14B_eagle3 [q32b]=AngelSlim/Qwen3-32B_eagle3 [q30a3b]=AngelSlim/Qwen3-a3B_eagle3 [llama31_8b]=yuhuili/EAGLE3-LLaMA3.1-Instruct-8B [dsr1_8b]=yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B [vicuna13b]=yuhuili/EAGLE3-Vicuna1.3-13B [gptoss20b]=./models/gpt-oss-20b-speculator.eagle3-mg)
declare -A MEXTRA=([dsr1_8b]="--no_system" [gptoss20b]="--torch_dtype bfloat16 --no_reasoning")
declare -A MEVAL=([dsr1_8b]="--no-system")
declare -A MPY=([gptoss20b]="export PY=/scratch/ll5914/conda_envs/rl4sd_tf455/bin/python;")

for m in $MODELS; do
  for v in $VARIANTS; do
    extra="--dataset_train mix600 --clip_range 0.2 --lr 5e-4 --n_steps 1024 --ent_coef 0.01 --ent_coef_end 0.0 ${MEXTRA[$m]}"
    eval_args="${MEVAL[$m]}"
    case $v in
      conv) ;;
      smdp) extra="$extra --reward_mode smdp" ;;
      smdp_rich) extra="$extra --reward_mode smdp --rich_width_obs" ;;
      smdp_rich_tile) extra="$extra --reward_mode smdp --rich_width_obs --size_map $TILE_SIZES"
                      eval_args="$eval_args --size_map $TILE_SIZES" ;;
      ddd_ltd_std) extra="$extra --reward_mode smdp --rich_width_obs $DDD_LTD_ARGS" ;;
      ddd_ltd) extra="$extra --reward_mode smdp --rich_width_obs --size_map $TILE_SIZES $DDD_LTD_ARGS"
               eval_args="$eval_args --size_map $TILE_SIZES" ;;
      *) echo "unknown variant $v"; exit 1 ;;
    esac
    name=s4_${m}_$v; dep=""
    for i in $(seq 1 $RETRIES); do
      id=$(sbatch --parsable --account=$ACCOUNT --partition=$PARTITION --gres=$GRES --cpus-per-task=$CPUS --mem=$MEM \
        --time=$TIME -J ${name}_r$i -o logs/${name}_r${i}_%j.out $dep \
        --wrap "${MPY[$m]} source scripts/hpc/env.sh; RESUME=1 TRAIN_ONLY=$TRAIN_ONLY EVAL_EAGER=1 TOTAL_TIMESTEPS=$STEPS EVAL_ARGS='$eval_args' bash scripts/hpc/train_select_eval.sh $name ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $extra")
      dep="--dependency=afterany:$id"; echo "${name}_r$i $id"
    done
  done
done
