# Acceptance length of the fixed EAGLE-3 tree on DeepSeek-R1-Distill-Llama-8B, to locate why our AL is far below the
# baselines': run from a repository root (ours or baselines/RADAR) with
#   PYTHONPATH=. python <ours>/analyze/diag_ds.py <sys|nosys> [n]
import json, sys, torch
from eagle.model.ea_model import EaModel

mode, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
SYS = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."
model = EaModel.from_pretrained(base_model_path="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                                ea_model_path="yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B", total_token=60, depth=8, top_k=10,
                                torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto", use_eagle3=True).eval()
tok = model.get_tokenizer()
qs = [json.loads(l)["turns"][0] for l in open("/home/ll5914/RL4SD/RL-for-Adaptive-Speculative-Trees/eagle/data/mt_bench/question.jsonl")][:n]
toks = steps = 0
for q in qs:
    msgs = ([{"role": "system", "content": SYS}] if mode == "sys" else []) + [{"role": "user", "content": q}]
    ids = tok([tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], add_special_tokens=False).input_ids
    out, new_token, idx = model.eagenerate(torch.as_tensor(ids).cuda(), temperature=0, log=True, is_llama3=True)
    toks += int(new_token); steps += int(idx) + 1
    print(f"new={int(new_token)} steps={int(idx) + 1} AL={int(new_token) / (int(idx) + 1):.2f}", flush=True)
print(f"RESULT {mode} AL={toks / steps:.2f}")
