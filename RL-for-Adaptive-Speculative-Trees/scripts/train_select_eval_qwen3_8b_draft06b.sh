# -mg joint policy for Qwen3-8B with the standalone Qwen3-0.6B drafter, on GPU 3: train (train_joint_qwen3_8b_draft06b.sh,
# Requires WANDB_ENTITY (your wandb entity) to read the training callback's validation history.
# same hyperparameters as the EAGLE-3 runs) -> best checkpoint by the training callback's val/tokens_per_s_raw (wandb;
# steps rounded to eval_freq) -> mt_bench, gsm8k, humaneval at T=0 and T=1 seeds 0-4.
#   setsid nohup conda run --no-capture-output -n mg_ltd bash mg06_repro.sh > checkpoints/qwen3_8b_draft06b_joint.pipeline.log 2>&1 &
ck=./checkpoints/qwen3_8b_draft06b_joint
base=Qwen/Qwen3-8B
ea=Qwen/Qwen3-0.6B
mkdir -p $ck
if ! grep -q "Model saved." $ck/train.log 2>/dev/null; then
    bash scripts/train/train_joint_qwen3_8b_draft06b.sh > $ck/train.log 2>&1
    grep -q "Model saved." $ck/train.log || { echo "FAILED train $(date)"; exit 1; }
fi
echo "TRAIN_DONE $(date)"
run_id=$(grep -o "runs/[a-z0-9]*" $ck/train.log | head -1 | cut -d/ -f2)
step=$(python -c "
import wandb,sys,os
r=wandb.Api().run(os.environ['WANDB_ENTITY']+'/speculative-decoding-rl/'+sys.argv[1])
h=[(round(x['_step']/20000)*20000,x['val/tokens_per_s_raw']) for x in r.scan_history(keys=['_step','val/tokens_per_s_raw']) if x.get('val/tokens_per_s_raw') is not None and x['_step']>0]
h.sort(key=lambda x:-x[1]); open(sys.argv[2],'w').write(''.join(f'{v} {s}\n' for s,v in h)); print(h[0][0])" $run_id $ck/val_summary.txt)
P=$ck/ppo_speculative_decoder_controller_step_$step.zip
[ -f $P ] || { echo "FAILED select ($run_id, step '$step')"; exit 1; }
echo "SELECTED $P (wandb run $run_id); val ranking in $ck/val_summary.txt"
for job in "0 0" "1.0 0" "1.0 1" "1.0 2" "1.0 3" "1.0 4"; do
    read t s <<< "$job"
    for b in mt_bench gsm8k humaneval; do
        if [ "$t" = 0 ]; then f=results/$b/qwen3_8b_draft06b_policy_t0.jsonl; else f=results/$b/qwen3_8b_draft06b_policy_t1_s$s.jsonl; fi
        [ -s $f ] && continue
        CUDA_VISIBLE_DEVICES=3 python -m eagle.evaluation.gen_ea_answer_qwen3 --bench-name $b \
            --depth 10 --top-k 10 --total-token 200 --temperature $t --seed $s --num-choices 1 \
            --base-model-path $base --ea-model-path $ea --use_dyn_joint --joint_model $P \
            --answer-file $f.tmp > $f.log 2>&1 && mv $f.tmp $f || echo "FAILED eval $b T=$t s$s"
    done
done
echo "ALL_DONE $(date)"
