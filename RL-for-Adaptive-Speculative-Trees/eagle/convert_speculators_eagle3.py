# Convert a vLLM `speculators` EAGLE-3 drafter (e.g. RedHatAI/*-speculator.eagle3) into the EAGLE checkpoint
# layout that eagle/model/ea_model.py loads: config.json (LlamaForCausalLMEagle3-style) + model.safetensors with
# `layers.0.*` renamed to `midlayer.*`. The drafter's own embed_tokens are dropped: cnets.Model loads the token
# embedding from the base model (load_emb), and we check that the two are identical.
#   python -m eagle.convert_speculators_eagle3 --src <speculators dir> --base <base model dir> --out <dir>
import argparse, glob, json, os
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--base", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

cfg = json.load(open(os.path.join(a.src, "config.json")))
t = cfg["transformer_layer_config"]
assert cfg.get("speculators_model_type") == "eagle3", cfg.get("speculators_model_type")
ids = cfg.get("eagle_aux_hidden_state_layer_ids")
assert ids is None, f"non-default aux layers {ids}: -mg uses (2, L//2, L-3)"

w = load_file(os.path.join(a.src, "model.safetensors"))
out = {}
for k, v in w.items():
    if k == "embed_tokens.weight":
        continue
    out[k.replace("layers.0.", "midlayer.", 1) if k.startswith("layers.0.") else k] = v.contiguous()

# the drafter's embedding must equal the base model's (cnets loads the latter)
idx = json.load(open(os.path.join(a.base, "model.safetensors.index.json")))["weight_map"]
with safe_open(os.path.join(a.base, idx["model.embed_tokens.weight"]), "pt") as f:
    base_emb = f.get_tensor("model.embed_tokens.weight")
diff = (base_emb.float() - w["embed_tokens.weight"].float()).abs().max().item()
print(f"embed_tokens max |drafter - base| = {diff:.3g}")

econf = {
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "hidden_size": t["hidden_size"],
    "intermediate_size": t["intermediate_size"],
    "num_attention_heads": t["num_attention_heads"],
    "num_key_value_heads": t["num_key_value_heads"],
    "head_dim": t["head_dim"],
    "num_hidden_layers": 1,
    "hidden_act": t.get("hidden_act", "silu"),
    "rms_norm_eps": t["rms_norm_eps"],
    "rope_theta": t.get("rope_theta", 10000.0),
    "rope_scaling": t.get("rope_scaling"),
    "max_position_embeddings": t.get("max_position_embeddings", 2048),
    "vocab_size": t["vocab_size"],
    "draft_vocab_size": cfg["draft_vocab_size"],
    "attention_bias": t.get("attention_bias", False),
    "mlp_bias": t.get("mlp_bias", False),
    "pretraining_tp": 1,
    "tie_word_embeddings": False,
    "norm_before_residual": cfg.get("norm_before_residual", False),
    "norm_before_fc": cfg.get("norm_before_fc", False),
    "converted_from": os.path.abspath(a.src),
}
os.makedirs(a.out, exist_ok=True)
json.dump(econf, open(os.path.join(a.out, "config.json"), "w"), indent=2)
save_file(out, os.path.join(a.out, "model.safetensors"))
print("wrote", a.out, "|", len(out), "tensors:", sorted(out))
