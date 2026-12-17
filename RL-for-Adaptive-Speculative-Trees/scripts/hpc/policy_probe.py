#!/usr/bin/env python3
"""CPU-only probing of the learned width policy (no GPU / target model needed).

The width actor is a deterministic function of a 103-dim observation
    [top-50 sorted cumulative path log-probs | top-50 sorted local log-probs | depth d, seq-len l, #candidates]
so we can query it directly on synthetic-but-faithful draft layers and compare against the two rule-based
baselines using exactly the same layers:
  * EAGLE-3 : width 10 on every layer, fixed depth 8
  * DDD     : width 10, max depth 10, early stop before draft steps {5,7,9} if logsumexp(top-10 cumulative) < -0.3
  * ours    : width K from the policy at each layer, K = 0 -> stop, max depth 10 (mirrors cnets.topK_genrate)

Draft model (synthetic): every node has a confidence c_n ~ Beta(mean=c, conc=CONC); its children's local probs are
geometric  p_i = c_n (1-c_n)^(i-1).  c is the knob "how predictable is the text" (low for open chat, high for code/math).
"""
import io, os, pickle, sys, zipfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
H_MAP = list(range(0, 101, 10))
N, MAX_DEPTH, TOPK, CONC = 50, 10, 10, 6.0


# ----------------------------------------------------------------------------------------------- policy
def best_ckpt(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    rows = [tuple(map(float, l.split())) for l in open(ckpt_dir / "val_summary.txt") if l.strip()]
    step = int(max((r for r in rows if r[0] > 0), key=lambda r: r[1])[0])
    return ckpt_dir / f"ppo_speculative_decoder_controller_step_{step}.zip", step


class WidthPolicy:
    def __init__(self, zip_path):
        zip_path = str(zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            st = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu")
        idx = sorted({int(k[len("width_net."):].split(".")[0]) for k in st if k.startswith("width_net.")})
        layers = []
        for i in idx:
            lin = torch.nn.Linear(st[f"width_net.{i}.weight"].shape[1], st[f"width_net.{i}.weight"].shape[0])
            lin.load_state_dict({"weight": st[f"width_net.{i}.weight"], "bias": st[f"width_net.{i}.bias"]})
            layers += [lin, torch.nn.ReLU()]
        self.net = torch.nn.Sequential(*layers)
        hw = torch.nn.Linear(st["width_action_head.weight"].shape[1], st["width_action_head.weight"].shape[0])
        hw.load_state_dict({"weight": st["width_action_head.weight"], "bias": st["width_action_head.bias"]})
        self.head = hw
        vn = pickle.load(open(zip_path[:-4] + "_vecnorm.pkl", "rb"))
        self.mean = torch.tensor(vn.obs_rms.mean[1:104], dtype=torch.float32)
        self.var = torch.tensor(vn.obs_rms.var[1:104], dtype=torch.float32)

    @torch.no_grad()
    def logits(self, obs):  # obs [B,103] numpy
        x = torch.as_tensor(obs, dtype=torch.float32)
        x = torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10, 10)
        return self.head(self.net(x))

    def width(self, obs):
        return np.array(H_MAP)[self.logits(obs).argmax(-1).numpy()]

    def probs(self, obs):
        return torch.softmax(self.logits(obs), -1).numpy()


# ----------------------------------------------------------------------------------------- synthetic draft
def node_conf(rng, c, n):
    a = c * CONC
    return np.clip(rng.beta(a, (1 - c) * CONC, size=n), 0.02, 0.995)


def children_logp(rng, c, n_parents, k):
    """[n_parents, k] local log-probs (sorted desc) of each parent's top-k children."""
    cn = node_conf(rng, c, n_parents)[:, None]
    i = np.arange(k)[None]
    return np.log(cn) + i * np.log1p(-cn)


class Layer:
    def __init__(self, cum, local):
        self.cum, self.local = cum.reshape(-1), local.reshape(-1)


def root_layer(rng, c):
    lp = children_logp(rng, c, 1, TOPK)
    return Layer(lp, lp)


def expand(rng, layer, k, c):
    sel = np.argsort(-layer.cum)[:k]
    lp = children_logp(rng, c, k, k)
    cum = layer.cum[sel][:, None] + lp
    return Layer(cum, lp)


def make_obs(layer, d, seq_len, total_cand):
    def top(a):
        s = np.sort(a)[::-1][:N]
        return np.concatenate([s, np.zeros(N - len(s))])
    return np.concatenate([top(layer.cum), top(layer.local), [d, seq_len, total_cand]]).astype(np.float32)


def ddd_stop(layer, step, x=-0.3, steps=(5, 7, 9)):
    if step in steps:
        b = np.sort(layer.cum)[::-1][:TOPK]
        return np.log(np.exp(b).sum()) < x
    return False


# ------------------------------------------------------------------------------------------------ rollouts
def rollout(method, c, seq_len, rng, policy=None):
    """Returns dict(depth=#drafted layers (cnet_step), widths=[K decided at each depth], q=top path prob per depth)."""
    layer, total, step, depth_max = root_layer(rng, c), TOPK, 0, MAX_DEPTH
    k, widths, qbar = TOPK, [], []
    if method == "eagle3":
        depth_max = 8
    while step < depth_max:
        if method == "ddd" and ddd_stop(layer, step + 1):
            break
        if method == "ours" and step >= 1:
            pass
        qbar.append(float(np.exp(layer.cum.max())))
        if method == "ours":
            if step >= 1:
                k = int(widths[-1])
                if k == 0:
                    break
            if step < depth_max - 1:
                widths.append(int(policy.width(make_obs(layer, step, seq_len, total)[None])[0]))
        else:
            widths.append(TOPK)
        k = min(k, len(layer.cum))
        layer = expand(rng, layer, k, c)
        total += k * k
        step += 1
    return dict(depth=step, widths=widths, qbar=qbar)


def width_at_ref_state(policy, c, d, seq_len, rng):
    """Width decision of the policy at depth d, on the state reached by the fixed width-10 reference expansion."""
    layer, total = root_layer(rng, c), TOPK
    for _ in range(d):
        layer = expand(rng, layer, TOPK, c)
        total += TOPK * TOPK
    return int(policy.width(make_obs(layer, d, seq_len, total)[None])[0]), float(np.exp(layer.cum.max()))
