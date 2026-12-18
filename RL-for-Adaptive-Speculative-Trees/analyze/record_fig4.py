# Record per-layer stop/width decisions and per-cycle size decisions during real T=0 generation, for the learned joint
# policy and for the EAGLE-3 / DDD rules, so that all three can be plotted against the same layer features
# (best path probability, draft tree depth, log-probability gap, gain in expected tokens).
#
# EAGLE-3 and DDD are expressed as width/size "actors" on the --no_pipeline path of cnets.topK_genrate (each layer's
# decision is made on that layer), which reproduces their trees exactly:
#   EAGLE-3: expand width 10 at depths 0..7, stop at 8; verify 60 tokens.
#   DDD:     expand width 10; before draft step s+1 in {5,7,9} stop if logsumexp(top-10 cumulative) < -0.3; cap 10; verify 60.
# The learned policy runs pipelined exactly as in evaluation; its decision at depth s is the width it outputs from layer s.
#   PYTHONPATH=. python analyze/record_fig4.py <policy|eagle3|ddd> <qwen3|llama|vicuna> <base> <ea> <out.json> [--joint ZIP]
import argparse, json, torch
from eagle.model.ea_model import EaModel

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["policy", "eagle3", "ddd"]); p.add_argument("family"); p.add_argument("base"); p.add_argument("ea")
p.add_argument("out"); p.add_argument("--joint", default=None); p.add_argument("--n_per_bench", type=int, default=80)
p.add_argument("--max_new_tokens", type=int, default=512)
a = p.parse_args()

SYSTEM = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."
use_joint = a.mode == "policy"
model = EaModel.from_pretrained(base_model_path=a.base, ea_model_path=a.ea, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                device_map="cuda", depth=10, top_k=10, total_token=200, use_eagle3=True,
                                use_dyn_joint=use_joint, joint_model=a.joint).eval()
tok = model.get_tokenizer()
W, Z = model.dyn_width_ffn, model.dyn_size_ffn
ROWS, SIZES, bench = [], [], [None]
last_gap = [None]


def feats(scores, step):
    s = scores.reshape(-1).float()
    mx, mn = s.max().item(), s.min().item()
    last_gap[0] = mx - mn
    return {"bench": bench[0], "s": int(step), "best_p": float(torch.exp(torch.tensor(mx))), "gap": mx - mn, "n": s.numel()}


class PolicyWidth(torch.nn.Module):  # pipelined, as evaluation
    def launch(self, obs): raise RuntimeError("launch_scores path expected")
    def launch_scores(self, scores, local, scalars):
        ROWS.append(feats(scores, scalars[0])); W.launch_scores(scores, local, scalars)
    def result(self):
        k = W.result(); ROWS[-1]["k"] = int(k); return k


class RuleWidth(torch.nn.Module):  # no_pipeline: decision on the current layer
    def __init__(self, rule): super().__init__(); self.rule, self.k = rule, None
    def launch_scores(self, scores, local, scalars):
        r = feats(scores, scalars[0]); s = r["s"]
        if self.rule == "eagle3":
            k = 10 if s < 8 else 0
        else:
            top = torch.topk(scores.reshape(-1).float(), min(10, scores.numel())).values
            k = 0 if (s + 1 in (5, 7, 9) and torch.logsumexp(top, 0).item() < -0.3) else 10
        r["k"] = k; ROWS.append(r); self.k = k
    def result(self): return self.k


class SizeRec(torch.nn.Module):
    def forward(self, obs):
        o = obs[0].float()
        size = int(Z(obs)) if use_joint else 60
        SIZES.append({"bench": bench[0], "gain": (o[-1] - o[202]).item(), "gap": last_gap[0], "size": size,
                      "depth": int(o[200].item())})
        return size


if use_joint:
    model.dyn_width_ffn = PolicyWidth()
else:
    model.dyn_width_ffn = RuleWidth(a.mode); model.ea_layer.no_pipeline = True
model.dyn_size_ffn = SizeRec()

llama = a.family in ("llama", "llama3chat")
for b in ["mt_bench", "gsm8k", "humaneval"]:
    bench[0] = b
    qs = [json.loads(l)["turns"][0] for l in open(f"eagle/data/{b}/question.jsonl")][: a.n_per_bench]
    for q in qs:
        kw = {"enable_thinking": False} if a.family == "qwen3" else {}
        pr = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True, **kw)
        x = torch.as_tensor(tok([pr], add_special_tokens=False).input_ids).cuda()
        with torch.no_grad():
            model.eagenerate(x, temperature=0, max_new_tokens=a.max_new_tokens, log=True, is_llama3=llama)
    print(a.mode, b, "width rows", len(ROWS), "size rows", len(SIZES), flush=True)
json.dump({"mode": a.mode, "width": ROWS, "size": SIZES}, open(a.out, "w"))
print("SAVED", a.out)
