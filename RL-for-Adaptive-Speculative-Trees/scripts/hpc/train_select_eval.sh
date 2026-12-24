#!/bin/bash
# Train the joint width/size agents, select the checkpoint with the best val tokens/s from the training log
# (wandb runs offline), then evaluate it at T=0 on mt_bench, gsm8k and humaneval. Run from the repository root.
#
#   bash scripts/hpc/train_select_eval.sh <name> <family> <base_model> <drafter> [extra rl_joint args...]
#   TOTAL_TIMESTEPS / EVAL_FREQ override the training length; EVAL_ARGS is passed to the eval scripts (e.g. "--question-end 3").
#   SKIP_TRAIN=1 selects from the checkpoints already saved (e.g. after the job was killed); BENCHES limits the benchmarks.
#   RESUME=1 continues training from the newest checkpoint in the run directory (after the job was killed).
#   TRAIN_ONLY=1 stops after training and checkpoint selection (hyperparameter search: compare val_summary.txt).
#   Extra arguments after the drafter go to rl_joint.py and override the defaults below (e.g. --ent_coef 0.1).
#   The name sets the checkpoint directory, so give each hyperparameter variant its own name.
set -e
NAME=$1; FAMILY=$2; BASE=$3; DRAFT=$4; shift 4
source scripts/hpc/env.sh
source scripts/hpc/resume.sh
ck=checkpoints/${NAME}_joint
mkdir -p $ck

if [ -z "$SKIP_TRAIN" ] && ! grep -q "Model saved." $ck/train.log 2>/dev/null; then
    RES=()
    last=$(ls $ck/ppo_speculative_decoder_controller_step_*.zip 2>/dev/null | sort -V | tail -1)
    if [ -n "$RESUME" ] && [ -n "$last" ]; then
        RES=(--rl_checkpoint_path $last); echo "RESUME from $last"
    else
        : > $ck/train.log
    fi
    WANDB_NAME=${NAME}_joint $PY -m rl.rl_joint \
        --base_model_path $BASE --ea_model_path $DRAFT \
        --data_dir ./eagle/data --dataset_train sharegpt500 --save_path $ck \
        --total_timesteps ${TOTAL_TIMESTEPS:-500000} --n_steps 2048 --batch_size 256 --n_epochs 10 \
        --eval_freq ${EVAL_FREQ:-20000} --n_val 50 --val_at_start --lr 1e-4 \
        --width_pi_arch 128 128 --size_pi_arch 256 128 --vf_arch 256 128 128 \
        --ent_coef 0.05 --vf_coef 1 --max_depth 10 --clip_range 0.1 --beam_width 10 --total_tokens 200 \
        "$@" "${RES[@]}" 2>&1 | stdbuf -oL tr '\r' '\n' | grep --line-buffered -v "it/s]$" >> $ck/train.log
    grep -q "Model saved." $ck/train.log || { echo "FAILED train $(date)"; exit 1; }
fi
echo "TRAIN_DONE $(date)"

grep -o "\[Val @ [0-9]*\] tokens/s_raw=[0-9.]*" $ck/train.log | sed 's/\[Val @ \([0-9]*\)\] tokens\/s_raw=/\1 /' \
    | sort -k2 -gr > $ck/val_summary.txt
step=$(awk -v f=${EVAL_FREQ:-20000} '$1>0 && $1 % f == 0 {print $1; exit}' $ck/val_summary.txt)
P=$ck/ppo_speculative_decoder_controller_step_$step.zip
[ -f "$P" ] || { echo "FAILED select (step '$step')"; exit 1; }
echo "SELECTED $P; ranking (step tokens/s) in $ck/val_summary.txt, step 0 = default EAGLE-3 tree"
[ -n "$TRAIN_ONLY" ] && exit 0

for b in ${BENCHES:-mt_bench gsm8k humaneval}; do
    f=results/$b/${NAME}_policy_t0.jsonl
    [ -s $f ] && continue
    mkdir -p results/$b
    $PY -m eagle.evaluation.gen_ea_answer_$FAMILY --bench-name $b --temperature 0 --seed 0 --num-choices 1 \
        --base-model-path $BASE --ea-model-path $DRAFT \
        --depth 10 --top-k 10 --total-token 200 --use_dyn_joint --joint_model $P \
        $EVAL_ARGS $(qbegin $f.tmp $b) --answer-file $f.tmp > $f.log 2>&1 && mv $f.tmp $f || echo "FAILED eval $b"
done
if [ -n "$EVAL_EAGER" ]; then
    for b in ${BENCHES:-mt_bench gsm8k humaneval}; do
        f=results/$b/${NAME}_eager_t0.jsonl
        [ -s $f ] && continue
        mkdir -p results/$b
        $PY -m eagle.evaluation.gen_ea_answer_$FAMILY --bench-name $b --temperature 0 --seed 0 --num-choices 1 \
            --base-model-path $BASE --ea-model-path $DRAFT \
            --depth 10 --top-k 10 --total-token 200 --use_dyn_joint --joint_model $P --eager \
            $EVAL_ARGS $(qbegin $f.tmp $b) --answer-file $f.tmp > $f.log 2>&1 && mv $f.tmp $f || echo "FAILED eager eval $b"
    done
fi
echo "ALL_DONE $(date)"
