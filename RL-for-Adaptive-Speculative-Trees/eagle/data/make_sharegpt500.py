"""Sample 500 random single-turn prompts (first human turn) from ShareGPT_Vicuna_unfiltered
(ShareGPT_V3_unfiltered_cleaned_split.json) into eagle/data/sharegpt500/question.jsonl.
Prompts must fit rl/rl_joint.py's 1748-token prompt limit under the gpt-oss tokenizer, so all 500 are used.
rl_joint.py --n_val 50 then holds out 50 of them (fixed seed) for validation: a 90/10 split.
    python eagle/data/make_sharegpt500.py"""
import json, os, random
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

src = hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json", repo_type="dataset")
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
convs = json.load(open(src))
random.Random(0).shuffle(convs)
out, seen = [], set()
for c in convs:
    t = c.get("conversations") or []
    # only conversation starts (later split chunks lack context), opened by a non-empty human turn
    if not c["id"].endswith("_0") or not t or t[0].get("from") != "human" or not t[0].get("value", "").strip():
        continue
    q = t[0]["value"].strip()
    if q in seen or len(tok.encode(q)) > 1400:  # leaves room for the system prompt and chat template
        continue
    seen.add(q)
    out.append({"question_id": len(out), "category": "sharegpt", "turns": [q]})
    if len(out) == 500:
        break
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sharegpt500")
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "question.jsonl"), "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in out)
print(len(out), "prompts ->", d)
