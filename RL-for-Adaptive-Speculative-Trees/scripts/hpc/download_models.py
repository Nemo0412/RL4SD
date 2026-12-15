import os
import sys
from huggingface_hub import snapshot_download

REPOS = [
    "Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B",
    "lmsys/vicuna-13b-v1.3", "yuhuili/EAGLE3-Vicuna1.3-13B",
    "Qwen/Qwen3-30B-A3B", "AngelSlim/Qwen3-a3B_eagle3",
    "Qwen/Qwen3-14B", "AngelSlim/Qwen3-14B_eagle3",
    "Qwen/Qwen3-32B", "AngelSlim/Qwen3-32B_eagle3",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B",
    "meta-llama/Llama-3.3-70B-Instruct", "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "google/gemma-4-31B-it", "google/gemma-4-31B-it-assistant", "Qwen/Qwen3-1.7B",
]

repos = sys.argv[1:] or REPOS
for repo in repos:
    path = snapshot_download(repo, ignore_patterns=["original/*", "*.pth", "*.gguf"],
                             token=os.environ.get("HF_TOKEN"), max_workers=8)
    print("DONE", repo, path, flush=True)
