# Record every width/size decision with its inputs (analyze/policy_obs3.py) for the pipelined and --no_pipeline
# joint policies of Llama 3.1 8B, Qwen3 8B and GPT-OSS-20B, at T=0 on all questions of mt_bench, gsm8k and humaneval.
# Behaviour only (no timing), so the models run in parallel: Llama on GPU 1, Qwen on GPU 2, GPT-OSS on GPU 3.
# Output: analysis/data/po3_<model>_<pipe|nopipe>.json (+ _obs.npy width inputs, _sobs.npy size inputs, .log).
# Set the checkpoints below to your own. PY_LLAMA / PY_QWEN / PY_GPTOSS pick the python of an environment that supports
# each target (GPT-OSS needs a newer transformers than the others); all default to `python`.
#   bash analyze/record_po3.sh            (from the repository root)
cd "$(dirname "$0")/.."; export PYTHONPATH=.; mkdir -p analysis/data
LB=meta-llama/Llama-3.1-8B-Instruct; LE=yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
QB=Qwen/Qwen3-8B; QE=AngelSlim/Qwen3-8B_eagle3
GB=openai/gpt-oss-20b; GE=./models/gpt-oss-20b-speculator.eagle3-mg
rec() {  # <gpu> <python> <name> <base> <ea> <ckpt> <tag> [args...]
    local g=$1 py=$2 n=$3 b=$4 ea=$5 c=$6 t=$7; shift 7; local o=analysis/data/po3_${t}.json
    [ -s $o ] && return
    CUDA_VISIBLE_DEVICES=$g $py analyze/policy_obs3.py $n $b $ea $c $o "$@" > ${o%.json}.log 2>&1 \
        && echo "OK $t $(date)" || echo "FAILED $t $(date)"
}
L8="--width_map 0 10 20 30 40 50 --size_map 25 50 75 100 125 150 175 200"  # old 6-width / 8-size Llama policies
( rec 1 ${PY_LLAMA:-python} llama $LB $LE checkpoints/sanity_test3/ppo_speculative_decoder_controller_step_170000.zip llama_pipe $L8
  rec 1 ${PY_LLAMA:-python} llama $LB $LE checkpoints/sanity_test4/ppo_speculative_decoder_controller_step_110000.zip llama_nopipe $L8 --no_pipeline ) &
( rec 2 ${PY_QWEN:-python} qwen3 $QB $QE checkpoints/qwen3_8b_joint_size60/ppo_speculative_decoder_controller_step_240000.zip qwen3_pipe \
      --width_map 0 10 20 30 40 50 --size_map 25 50 60 75 100 125 150 175 200
  rec 2 ${PY_QWEN:-python} qwen3 $QB $QE checkpoints/joint_qwen3_8b_nopipe/ppo_speculative_decoder_controller_step_480000.zip qwen3_nopipe --no_pipeline ) &
( rec 3 ${PY_GPTOSS:-python} gptoss $GB $GE checkpoints/gpt_oss_20b_joint_sg500/ppo_speculative_decoder_controller_step_260000.zip gptoss_pipe
  rec 3 ${PY_GPTOSS:-python} gptoss $GB $GE checkpoints/joint_gptoss_nopipe/ppo_speculative_decoder_controller_step_340000.zip gptoss_nopipe --no_pipeline ) &
wait; echo "ALL_DONE $(date)"
