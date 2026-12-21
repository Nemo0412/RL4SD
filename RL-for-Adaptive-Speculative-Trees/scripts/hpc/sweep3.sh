#!/bin/bash
# Round-3 search for a larger margin over DDD, on top of the round-2 best (--ent_coef 0.01 --lr 3e-4, 260k steps):
#   data  train on eagle/data/mix600 (ShareGPT + GSM8K train + MBPP train, no test prompts) instead of sharegpt500
#   fine  finer small widths, so that confident drafts can grow narrow, chain-like trees
#   deep  allow trees down to depth 14 (DDD and the default policy stop at 10)
# Each variant trains, selects by validation and evaluates on the test benchmarks (val sets differ between training
# sets, so variants are compared on test speedup). Jobs are chained with RESUME=1 to survive the cluster's kills.
#   bash scripts/hpc/sweep3.sh            (MODELS / VARIANTS override the defaults)
cd "$(dirname "$0")/../.."
ACCOUNT=torch_pr_674_tandon_advanced; PARTITION=h100_tandon; RETRIES=${RETRIES:-3}
MODELS=${MODELS:-"q8b q32b"}
VARIANTS=${VARIANTS:-"data fine deep"}
FINE="0 2 4 6 8 10 15 20 30 50 70 100"
declare -A FAM=([q8b]=qwen3 [q32b]=qwen3 [q14b]=qwen3 [llama31_8b]=llama3chat [vicuna13b]=vicuna)
declare -A BASE=([q8b]=Qwen/Qwen3-8B [q32b]=Qwen/Qwen3-32B [q14b]=Qwen/Qwen3-14B [llama31_8b]=meta-llama/Llama-3.1-8B-Instruct [vicuna13b]=lmsys/vicuna-13b-v1.3)
declare -A DRAFT=([q8b]=AngelSlim/Qwen3-8B_eagle3 [q32b]=AngelSlim/Qwen3-32B_eagle3 [q14b]=AngelSlim/Qwen3-14B_eagle3 [llama31_8b]=yuhuili/EAGLE3-LLaMA3.1-Instruct-8B [vicuna13b]=yuhuili/EAGLE3-Vicuna1.3-13B)
for m in $MODELS; do
  for v in $VARIANTS; do
    extra="--ent_coef 0.01 --lr 3e-4"; eval_args=""
    case $v in
      data) extra="$extra --dataset_train mix600" ;;
      fine) extra="$extra --width_map $FINE"; eval_args="--width_map $FINE" ;;
      deep) extra="$extra --max_depth 14"; eval_args="--depth 14" ;;
      datafine) extra="$extra --dataset_train mix600 --width_map $FINE"; eval_args="--width_map $FINE" ;;
      datadeep) extra="$extra --dataset_train mix600 --max_depth 14"; eval_args="--depth 14" ;;
      *) echo "unknown variant $v"; exit 1 ;;
    esac
    name=s3_${m}_$v; dep=""
    for i in $(seq 1 $RETRIES); do
      id=$(sbatch --parsable --account=$ACCOUNT --partition=$PARTITION --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G \
        --time=1-00:00:00 -J ${name}_r$i -o logs/${name}_r${i}_%j.out $dep \
        --wrap "source scripts/hpc/env.sh; RESUME=1 TOTAL_TIMESTEPS=260000 EVAL_ARGS='$eval_args' bash scripts/hpc/train_select_eval.sh $name ${FAM[$m]} ${BASE[$m]} ${DRAFT[$m]} $extra")
      dep="--dependency=afterany:$id"; echo "${name}_r$i $id"
    done
  done
done
