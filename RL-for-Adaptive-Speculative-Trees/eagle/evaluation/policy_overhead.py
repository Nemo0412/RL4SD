"""Estimate the true wall-clock overhead of the one-ahead joint (width + size) policy.

Host-side timers around the policy calls would also count time spent waiting on drafting work already queued on the GPU.
Instead, each prompt is generated with the real policy (recording its actions) and with those
actions replayed, which builds the same trees at temperature 0. Modes:
  O  old width path (_fill_width_obs + launch), real policy  -> reference actions/outputs
  F  old width path, replayed actions (obs still built, no width policy)
  A  fused width path (launch_scores: obs built inside the CUDA graph), real policy
  B  fused width path, replayed actions (no width obs, no width policy)
Width policy only: the size policy runs for real only in an untimed reference run that records
both policies' actions; every timed mode replays the size actions. O - B and A - B are the
width-policy overheads of the two paths, F - B is the cost of _fill_width_obs. O and A must
reproduce the reference's width actions and outputs exactly.

python -m eagle.evaluation.policy_overhead --joint_model <ckpt.zip>
"""
import argparse, json, re, time
import torch
from eagle.model.ea_model import EaModel

p = argparse.ArgumentParser()
p.add_argument("--base-model-path", default="meta-llama/Llama-3.1-8B-Instruct")
p.add_argument("--ea-model-path", default="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B")
p.add_argument("--joint_model", required=True)
p.add_argument("--question-file", default="eagle/data/mt_bench/question.jsonl")
p.add_argument("--num-questions", type=int, default=20)
p.add_argument("--repeats", type=int, default=2)
p.add_argument("--gptoss", action="store_true", help="bf16, depth 10, harmony prompt (date pinned, reasoning off) as gen_ea_answer_gptoss.py")
args = p.parse_args()

model = EaModel.from_pretrained(
    base_model_path=args.base_model_path, ea_model_path=args.ea_model_path,
    total_token=200, depth=10 if args.gptoss else 11, top_k=10, torch_dtype=torch.bfloat16 if args.gptoss else torch.float16, low_cpu_mem_usage=True,
    device_map="auto", use_dyn_joint=True, joint_model=args.joint_model,
).eval()
tok = model.get_tokenizer()
real_w, real_s = model.dyn_width_ffn, model.dyn_size_ffn


class Width(torch.nn.Module):  # EaModel registers the policies as submodules
    """Old width path. Real policy that records its actions (log given), or replay of a log."""
    def __init__(self, log=None, replay=None):
        super().__init__()
        self.log, self.replay = log, iter(replay) if replay is not None else None
    def launch(self, obs):
        if self.replay is None: real_w.launch(obs)
    def result(self):
        if self.replay is not None: return next(self.replay)
        k = real_w.result(); self.log.append(k); return k


class FusedWidth(Width):
    """Fused width path: topK_genrate calls launch_scores() instead of building the obs."""
    def launch_scores(self, scores, local, scalars):
        if self.replay is None: real_w.launch_scores(scores, local, scalars)


class Size(Width):
    def forward(self, obs):
        if self.replay is not None: return next(self.replay)
        s = int(real_s(obs)); self.log.append(s); return s


def run(ids, mode, logs=None):
    if logs is None:  # untimed reference: both policies real, actions recorded
        logs = ([], [])
        w, s = FusedWidth(log=logs[0]), Size(log=logs[1])
    else:
        wl = []
        cls = {"O": Width, "F": Width, "A": FusedWidth, "B": FusedWidth}[mode]
        w = cls(log=wl) if mode in "OA" else cls(replay=logs[0])
        s = Size(replay=logs[1])
        logs = (wl, logs[1])
    model.dyn_width_ffn, model.dyn_size_ffn = w, s
    torch.cuda.synchronize(); t0 = time.time()
    out, new_token, _, _, _ = model.eagenerate(ids, temperature=0.0, log=True, is_llama3=not args.gptoss, pre_len=True)
    torch.cuda.synchronize()
    return out, time.time() - t0, None, int(new_token), len(model.layer_ks), logs


with open(args.question_file) as f:
    questions = [json.loads(l) for l in f][:args.num_questions]

MODES = "OFAB"
T = {m: 0.0 for m in MODES}
n_tok = n_cyc = n_dec = dropped = 0
with torch.no_grad():
    for i, q in enumerate(questions):
        msgs = [{"role": "user", "content": q["turns"][0]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if args.gptoss:
            text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", text) + "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
        ids = torch.as_tensor(tok([text], add_special_tokens=False).input_ids).cuda()
        ref_out, *_, logs = run(ids, "R")  # record (also serves as warmup)
        for r in range(args.repeats):
            res = {}
            for m in MODES[r % 4:] + MODES[:r % 4]:  # rotate order against clock drift
                res[m] = run(ids, m, logs)
            if not (all(torch.equal(res[m][0], ref_out) for m in MODES)
                    and all(res[m][5][0] == logs[0] for m in "OA")):
                dropped += 1; continue
            for m in MODES: T[m] += res[m][1]
            n_tok += res["O"][3]; n_cyc += res["O"][4]; n_dec += len(logs[0])
        print(f"[{i + 1}/{len(questions)}] " + "  ".join(f"{m} {T[m]:.2f}s" for m in MODES))

model.dyn_width_ffn, model.dyn_size_ffn = real_w, real_s
print(f"\nruns kept {args.num_questions * args.repeats - dropped} (dropped {dropped} diverged), "
      f"cycles {n_cyc}, width decisions {n_dec} ({n_dec / n_cyc:.2f}/cycle), tokens {n_tok}")
for m, name in zip(MODES, ("old path, policy", "old path, replay", "fused, policy", "fused, replay")):
    print(f"{m} {name:22s} {n_tok / T[m]:7.2f} tok/s")
for name, a, b in (("old path total ", "O", "B"), ("fused total    ", "A", "B"), ("_fill_width_obs", "F", "B")):
    oh = T[a] - T[b]
    print(f"{name}: {oh:7.3f}s = {100 * oh / T[a]:5.2f}% of wall, {1e6 * oh / n_cyc:6.1f} us/cycle, "
          f"{1e6 * oh / n_dec:6.1f} us/decision")
print(f"fused vs old path: {n_tok / T['A'] - n_tok / T['O']:+.2f} tok/s")
