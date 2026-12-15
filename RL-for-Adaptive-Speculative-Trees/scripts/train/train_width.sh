export CUDA_VISIBLE_DEVICES=0

# Model Paths
base_model_path="meta-llama/Llama-3.1-8B-Instruct"
ea_model_path="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
rl_checkpoint_path=""  # Leave empty to start from scratch

# Data and Save Directories
data_dir="./eagle/data"
dataset_train="mixed"
save_path="checkpoints2/runback3"

python3 -m rl.rl_width \
    --base_model_path ${base_model_path} \
    --ea_model_path ${ea_model_path} \
    --rl_checkpoint_path "${rl_checkpoint_path}" \
    --data_dir ${data_dir} \
    --dataset_train ${dataset_train} \
    --save_path ${save_path} \
    --total_timesteps 1000000 \
    --batch_size 128 \
    --n_steps 2048 \
    --lr 1e-4 \
    --pi_arch 128 64 \
    --vf_arch 128 128 64 \
    --gamma 0.999 \
    --n_epochs 20 \
    --ent_coef 0.05 \
    --vf_coef 1 \
    --max_depth 8 \
    --clip_range 0.1 \
    --beam_width 50 \
    --total_tokens 60 \
    --eval_freq 10000 \
    --warmup_timesteps 4096 \
    --freeze_actor_steps 4096 \

