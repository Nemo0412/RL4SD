"""Check the env's per-cycle time (used for the reward) against real inference time.

For each fixed tree shape (width w for every layer after the first, depth D, verify size S),
the same prompts are generated
  env:  SpeculativeDecodingEnv driven by a scripted agent; per-cycle env.time is recorded
  real: eagenerate with fixed width/size wrappers (no policy cost, no syncs of their own);
        per-cycle time = host time between consecutive size calls (one per cycle; every
        cycle has .tolist() syncs, so the intervals sum to the true wall time)
Neither charges any policy cost, so the two should agree if env.time is accurate.

python -m rl.check_env_timing
"""
import argparse, json, sys, time

p = argparse.ArgumentParser()
p.add_argument("--base_model_path", default="meta-llama/Llama-3.1-8B-Instruct")
p.add_argument("--ea_model_path", default="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B")
p.add_argument("--question-file", default="eagle/data/mt_bench/question.jsonl")
p.add_argument("--num-questions", type=int, default=6)
p.add_argument("--max-new-tokens", type=int, default=256)
args = p.parse_args()
sys.argv = [sys.argv[0], "--max_depth", "11", "--beam_width", "10", "--total_tokens", "200"]  # rl_joint parses at import

import numpy as np
import torch
from rl.rl_joint import SpeculativeDecodingEnv, H_MAP, SIZE_MAP
from eagle.model.ea_model import EaModel

CONFIGS = [  # (width w, depth D, size S)
    (10, 2, 50), (10, 5, 50), (10, 8, 50), (10, 11, 50),
    (10, 5, 200), (10, 11, 200), (30, 5, 200), (50, 8, 200),
]

model = EaModel.from_pretrained(
    base_model_path=args.base_model_path, ea_model_path=args.ea_model_path,
    torch_dtype=torch.float16, low_cpu_mem_usage=True, depth=11, top_k=10, total_token=200,
    use_eagle3=True, use_dyn_len=False,
).to("cuda").eval()
tok = model.get_tokenizer()
SYSTEM = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."
prompts = []
with open(args.question_file) as f:
    for line in list(f)[:args.num_questions]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.loads(line)["turns"][0]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(tok.encode(text, add_special_tokens=False, return_tensors="pt"))


class FixedWidth(torch.nn.Module):
    """One-ahead width wrapper: the width chosen at cnet_step c is used for layer c + 1."""
    def __init__(self, w, D):
        super().__init__(); self.w, self.D = w, D
    def launch(self, obs):  # never called (launch_scores is used) but selects topK_genrate's one-ahead path
        raise NotImplementedError
    def launch_scores(self, scores, local, scalars):
        self.k = self.w if scalars[0] + 1 < self.D else 0
    def result(self):
        return self.k


class FixedSize(torch.nn.Module):
    def __init__(self, S):
        super().__init__(); self.S, self.stamps = S, []
    def forward(self, obs):
        self.stamps.append(time.time())
        return self.S


def run_env(ids, w, D, S):
    env = SpeculativeDecodingEnv(model, None, [ids])
    env.finished_overall_generation = True
    env.reset()
    times = []
    while True:
        if env.mode == 0:
            a = H_MAP.index(w if env.cnet_step + 1 < D else 0)
        else:
            a = SIZE_MAP.index(S)
        _, _, terminated, _, _ = env.step(a)
        if terminated:
            times.append(env.time)
            if env.finished_overall_generation or env.new_token_count >= args.max_new_tokens:
                return times
            env.reset()


def run_real(ids, w, D, S):
    model.dyn_width_ffn, model.dyn_size_ffn = FixedWidth(w, D), FixedSize(S)
    model.eagenerate(ids.cuda(), temperature=0.0, max_new_tokens=args.max_new_tokens, log=True, is_llama3=True)
    torch.cuda.synchronize()
    stamps = model.dyn_size_ffn.stamps
    model.dyn_width_ffn = model.dyn_size_ffn = None
    return list(np.diff(stamps))


with torch.no_grad():
    run_env(prompts[0], 10, 5, 50); run_real(prompts[0], 10, 5, 50)  # warmup
    print(f"{'w':>3} {'D':>3} {'S':>4} | {'cycles env/real':>15} | {'env ms':>7} {'real ms':>8} | env/real")
    for w, D, S in CONFIGS:
        env_t, real_t = [], []
        for ids in prompts:
            env_t += run_env(ids, w, D, S)
            real_t += run_real(ids, w, D, S)
        e, r = 1e3 * np.mean(env_t), 1e3 * np.mean(real_t)
        print(f"{w:>3} {D:>3} {S:>4} | {len(env_t):>7}/{len(real_t):<7} | {e:7.2f} {r:8.2f} | {e / r:6.3f}")
