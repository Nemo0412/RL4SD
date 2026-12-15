export CUDA_VISIBLE_DEVICES=3  # run in conda env mg_gptoss (torch 2.8, transformers 4.57.1, MXFP4 kernels)
export WANDB_NAME=gpt_oss_20b_joint

# Model Paths
base_model_path=openai/gpt-oss-20b  # MXFP4 experts
ea_model_path="./models/gpt-oss-20b-speculator.eagle3-mg"  # RedHatAI/gpt-oss-20b-speculator.eagle3 via eagle/convert_speculators_eagle3.py

# Data and Save Directories
data_dir="./eagle/data"
dataset_train="sharegpt500"  # 500 ShareGPT conversation starts (eagle/data/make_sharegpt500.py); 450 train / 50 val
save_path="./checkpoints/gpt_oss_20b_joint"  # SIZE_MAP with 60 (9 size actions), same hyperparameters as Qwen3-8B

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
    --device_map cuda \
    --torch_dtype bfloat16 \
    --no_reasoning \
    # --freeze_actor_steps 4096 \
