# Record every width decision (with its 103-dim obs) and every size decision (with its size obs) of a joint policy during
# T=0 generation, for pipelined (one-ahead) or --no_pipeline (sequential) policies. Prompts: system prompt + first turn,
# all questions of mt_bench, gsm8k and humaneval. Decisions are the policy's own (graphed actor, argmax).
#   PYTHONPATH=. python analyze/policy_obs3.py <llama|qwen3|gptoss> <base> <ea> <joint.zip> <out.json> [--no_pipeline]
#       [--width_map ...] [--size_map ...]
import argparse, json, re, numpy as np, torch
from eagle.model.ea_model import EaModel
p = argparse.ArgumentParser()
p.add_argument("name"); p.add_argument("base"); p.add_argument("ea"); p.add_argument("joint"); p.add_argument("out")
p.add_argument("--no_pipeline", action="store_true")
p.add_argument("--width_map", type=int, nargs="+", default=None); p.add_argument("--size_map", type=int, nargs="+", default=None)
a = p.parse_args()
SYSTEM = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."
model = EaModel.from_pretrained(base_model_path=a.base, ea_model_path=a.ea, torch_dtype=torch.bfloat16 if a.name == "gptoss" else torch.float16,
                                low_cpu_mem_usage=True, device_map="cuda", depth=10, top_k=10, total_token=200, use_eagle3=True,
                                use_dyn_joint=True, joint_model=a.joint, width_map=a.width_map, size_map=a.size_map).eval()
model.ea_layer.no_pipeline = a.no_pipeline
tok = model.get_tokenizer(); llama = a.name == "llama"
W, Z = model.dyn_width_ffn, model.dyn_size_ffn
cycles, cur, OBS, SOBS = [], [], [], []

class WidthRec(torch.nn.Module):
    # No launch_scores, so topK_genrate builds the obs with _fill_width_obs and it is visible here. Pipelined: launch()/result()
    # (one ahead, as eval). Sequential: no launch either, so topK_genrate calls forward(obs) for the current layer.
    def launch(self, obs):
        cur.append({"step": int(obs[0, 100].item())}); OBS.append(obs[0].float().cpu().numpy().copy()); W.launch(obs)
    def result(self):
        k = W.result(); cur[-1]["k"] = k; return k
    def forward(self, obs):  # sequential path; clip to the layer's node count as topK_genrate's launch_scores branch
        o = obs[0].float().cpu().numpy().copy(); OBS.append(o)
        k = W(obs); n = 10 if int(o[100]) == 0 else cur[-1]["k"] ** 2  # layer 1 holds top_k nodes, then k_prev^2
        k = min(k, n)
        cur.append({"step": int(o[100]), "k": k}); return k
if not a.no_pipeline:
    del WidthRec.forward
else:
    del WidthRec.launch, WidthRec.result

class SizeRec(torch.nn.Module):
    def forward(self, obs):
        global cur
        s = Z(obs); SOBS.append(obs[0].float().cpu().numpy().copy()); cycles.append({"width": cur, "size": s}); cur = []; return s
model.dyn_width_ffn, model.dyn_size_ffn = WidthRec(), SizeRec()

res = {"H_MAP": list(W.action_map), "SIZE_MAP": list(Z.action_map), "no_pipeline": a.no_pipeline, "bench": {}}
for b in ["mt_bench", "gsm8k", "humaneval"]:
    qs = [json.loads(l)["turns"][0] for l in open(f"eagle/data/{b}/question.jsonl")]
    cycles.clear(); check = []
    for q in qs:
        kw = {} if llama or a.name == "gptoss" else {"enable_thinking": False}
        pr = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, **kw)
        if a.name == "gptoss":  # as rl_joint --no_reasoning
            pr = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", pr) + "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
        x = torch.as_tensor(tok([pr], add_special_tokens=False).input_ids).cuda()
        n0 = len(cycles)
        with torch.no_grad():
            model.eagenerate(x, temperature=0, max_new_tokens=512, log=True, is_llama3=llama)
        check.append((model.layer_ks, cycles[n0:]))
    # recorded widths must reproduce eagenerate's per-cycle expansion widths (layer_ks[0] is layer 1, then one per expansion;
    # pipelined: the first expansion is top_k, decided by nobody). eagenerate's log skips each turn's first (prefill) cycle.
    bad = 0
    for ks_list, cyc in check:
        for ks, c in zip(ks_list, cyc[1:]):
            chosen = [d["k"] for d in c["width"]]
            nz = chosen[:chosen.index(0)] if 0 in chosen else chosen
            bad += list(ks[1:] if a.no_pipeline else ks[2:]) != nz[:len(ks) - (1 if a.no_pipeline else 2)]
    print(a.name, b, len(cycles), "cycles, width mismatches:", bad, flush=True)
    res["bench"][b] = list(cycles)
np.save(a.out.replace(".json", "_obs.npy"), np.stack(OBS))
np.save(a.out.replace(".json", "_sobs.npy"), np.stack(SOBS))
json.dump(res, open(a.out, "w"))
