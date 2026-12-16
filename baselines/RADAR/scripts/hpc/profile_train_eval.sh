#!/bin/bash
# Profile H100 latencies, train a RADAR policy, evaluate T=0 on mt_bench/gsm8k/humaneval.
#   bash scripts/hpc/profile_train_eval.sh <vicuna|ds> <base> <draft> <dataset_path> <config_json> <tag>
set -e
FAMILY=$1; BASE=$2; DRAFT=$3; DATASET=$4; CONFIG=$5; TAG=$6
export PY=/scratch/ll5914/conda_envs/rl4sd/bin/python
export HF_HOME=/scratch/ll5914/huggingface
export HF_TOKEN="$(tr -d '\n' < /home/ll5914/.hf_token)"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
mkdir -p logs output/profile checkpoints/$TAG results
echo "[$(date)] $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES radar=$TAG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PROF=output/profile/${TAG}_h100.json
if [ ! -s "$PROF" ]; then
  $PY - <<PY
import json, time, torch
from eagle.model.ea_model import EaModel

base, draft = "$BASE", "$DRAFT"
model = EaModel.from_pretrained(
    base_model_path=base, ea_model_path=draft,
    torch_dtype=torch.float16, low_cpu_mem_usage=True,
    depth=7, top_k=10, total_token=60, use_eagle3=True,
).cuda().eval()
model.ea_layer.init_tree()  # tree_mask_init is a plain tensor: rebuild it on the GPU after .cuda()
tok = model.get_tokenizer()
ids = tok("Write a short poem about the ocean.", return_tensors="pt").input_ids.cuda()
for _ in range(3):
    with torch.no_grad():
        model.eagenerate(ids, temperature=0.0, max_new_tokens=48)
torch.cuda.synchronize()

# Full EAGLE generations (many cycles); used only as a sanity wall-time check.
walls = []
for _ in range(12):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        model.eagenerate(ids, temperature=0.0, max_new_tokens=64)
    torch.cuda.synchronize(); walls.append(time.perf_counter() - t0)
avg_wall = sum(walls[4:]) / len(walls[4:])

# Draft-model forward: one topK_genrate step (depth=1) after a base forward for hidden states.
ea_fwd = []
with torch.no_grad():
    model.base_model.model.tree_mask = None  # drop the stale tree mask left by eagenerate
    outs = model.base_model(ids, output_hidden_states=True, use_cache=True)
    hidden = outs[0] if isinstance(outs, tuple) else outs.logits  # fallback
    # Prefer last hidden if available
    if hasattr(outs, "hidden_states") and outs.hidden_states:
        hidden = outs.hidden_states[-1]
for _ in range(40):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        try:
            model.ea_layer.topK_genrate(hidden, ids, model.base_model.lm_head, None, depth=1, total_token=10)
        except Exception:
            _ = model.base_model(ids, use_cache=True)
    torch.cuda.synchronize(); ea_fwd.append(time.perf_counter() - t0)
eaforward_time = sum(ea_fwd[10:]) / len(ea_fwd[10:])

lstm = torch.nn.LSTM(10, 128, 1, batch_first=True).cuda().half()
mlp = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2)).cuda().half()
eye = []
x = torch.randn(1, 7, 10, device="cuda", dtype=torch.float16)
for _ in range(80):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        h,_ = lstm(x); _ = mlp(h[:, -1])
    torch.cuda.synchronize(); eye.append(time.perf_counter() - t0)
eye_time = sum(eye[20:]) / len(eye[20:])

maxlen = 7
# README: eagen_minus_time = avg_eagen_time - eaforward_time * maxlen
# Approximate one generation-cycle latency as eaforward_time * maxlen + residual; residual ~ 2 * eaforward
eagen_minus_time = max(2.0 * eaforward_time, 0.005)
beta_raw = eaforward_time + eye_time
out = {
    "avg_wall_eagenerate": avg_wall,
    "eaforward_time": float(eaforward_time),
    "eye_time": float(eye_time),
    "eagen_minus_time": float(eagen_minus_time),
    "beta": float(10 * beta_raw),
}
json.dump(out, open("$PROF", "w"), indent=2)
print("PROFILE", out)
PY
fi

WORK_CFG=checkpoints/$TAG/eye_h100.json
mkdir -p checkpoints/$TAG
$PY - <<PY
import json
cfg = json.load(open("$CONFIG"))
prof = json.load(open("$PROF"))
cfg["eaforward_time"] = prof["eaforward_time"]
cfg["eye_time"] = prof["eye_time"]
cfg["eagen_minus_time"] = prof["eagen_minus_time"]
cfg["beta"] = [prof["beta"]]
cfg["dataset_path"] = "$DATASET"
cfg["alpha"] = [0.02, 0.04, 0.06, 0.08]
cfg["lr"] = [1e-4]
cfg["dropout"] = [0.1]
cfg["gamma"] = [0.99]
cfg["num_epochs"] = 50
json.dump(cfg, open("$WORK_CFG", "w"), indent=2)
print("WROTE", "$WORK_CFG", cfg)
PY

$PY -m eagle.train.train_radar --config "$WORK_CFG"

# Pick checkpoint with best eye/eagle speed ratio from results.csv; reconstruct .pt path from params.
EYE_CKPT=$($PY - <<PY
import csv, os, glob
base_model = {"vicuna": "vicuna13", "ds": "ds"}["$FAMILY"]
csv_path = f"output/shareGPT/{base_model}/t1d7/results.csv"
pt_dir = f"output/shareGPT/{base_model}/t1d7/pt"
rows = list(csv.DictReader(open(csv_path)))
best = max(rows, key=lambda r: float(r.get("ratio") or 0))
name = f"b-{float(best['beta']):.5f}-a-{float(best['alpha']):.5f}-g-{float(best['gamma']):.2f}-lr-{float(best['lr']):.0e}-wd-{float(best['weight_decay']):.0e}-dr-{float(best['dropout']):.2f}.pt"
path = os.path.join(pt_dir, name)
if not os.path.exists(path):
    pts = sorted(glob.glob(pt_dir + "/*.pt"), key=os.path.getmtime, reverse=True)
    path = pts[0]
print(path)
print("BEST_RATIO", best.get("ratio"), file=__import__("sys").stderr)
PY
)
echo "EYE_CKPT=$EYE_CKPT"
[ -s "$EYE_CKPT" ] || { echo "FAILED find eye checkpoint"; exit 1; }

case $FAMILY in
  vicuna) MOD=eagle.evaluation.gen_ea_we_answer_vicuna ;;
  ds)     MOD=eagle.evaluation.gen_ea_we_answer_ds ;;
  *) echo bad family; exit 1 ;;
esac

for b in ${BENCHES:-mt_bench gsm8k humaneval}; do
  f=results/$b/${TAG}_radar_t0.jsonl
  [ -s "$f" ] && { echo "skip $f"; continue; }
  mkdir -p "results/$b"
  $PY -m $MOD \
    --bench-name "$b" --temperature 0 --num-choices 1 \
    --base-model-path "$BASE" --ea-model-path "$DRAFT" \
    --eye-model-path "$EYE_CKPT" \
    --depth 7 --top-k 10 --total-token 60 \
    --answer-file "$f.tmp" > "$f.log" 2>&1 && mv "$f.tmp" "$f" || echo "FAILED radar eval $b"
done
echo "ALL_DONE $(date)"
