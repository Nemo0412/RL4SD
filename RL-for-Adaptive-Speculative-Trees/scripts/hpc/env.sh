# Environment for Slurm jobs on the NYU Torch cluster. Source from the repository root.
export PY=${PY:-/scratch/ll5914/conda_envs/rl4sd/bin/python}  # jobs may preset PY (e.g. GPT-OSS needs transformers>=4.55)
export HF_HOME=/scratch/ll5914/huggingface
export HF_TOKEN="$(tr -d '\n' < /home/ll5914/.hf_token)"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=$PWD/logs
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
mkdir -p logs results checkpoints
echo "[$(date)] $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
