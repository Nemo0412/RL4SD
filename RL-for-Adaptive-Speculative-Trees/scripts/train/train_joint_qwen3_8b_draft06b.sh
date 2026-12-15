export CUDA_VISIBLE_DEVICES=3
export WANDB_NAME=qwen3_8b_draft06b_joint

# Model Paths
base_model_path="Qwen/Qwen3-8B"
ea_model_path=Qwen/Qwen3-0.6B  # standalone drafter Qwen3-0.6B (full vocab), eagle/model/standalone_draft.py

# Data and Save Directories
data_dir="./eagle/data"
dataset_train="sharegpt500"  # 500 ShareGPT conversation starts (eagle/data/make_sharegpt500.py); 450 train / 50 val
save_path="./checkpoints/qwen3_8b_draft06b_joint"  # SIZE_MAP with 60 (9 size actions), same hyperparameters

mkdir -p ${save_path}

python3 -m rl.rl_joint \
    --base_model_path ${base_model_path} \
    --ea_model_path ${ea_model_path} \
    --data_dir ${data_dir} \
    --dataset_train ${dataset_train} \
    --save_path ${save_path} \
    --total_timesteps 500000 \
    --n_steps 2048 \
    --batch_size 256 \
    --n_epochs 10 \
    --eval_freq 20000 \
    --n_val 50 \
    --val_at_start \
    --lr 1e-4 \
    --width_pi_arch 128 128 \
    --size_pi_arch 256 128 \
    --vf_arch 256 128 128 \
    --ent_coef 0.05 \
    --vf_coef 1 \
    --max_depth 10 \
    --clip_range 0.1 \
    --beam_width 10 \
    --total_tokens 200 \
    # --freeze_actor_steps 4096 \
