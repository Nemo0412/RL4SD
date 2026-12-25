"""Joint width + size draft policy for EAGLE speculative decoding, trained with MAPPO-style CTDE.

Two cooperating agents shape each draft-and-verify cycle:
  - width actor: before each draft layer, picks how many nodes to expand (H_MAP; 0 = stop drafting);
  - size actor:  after drafting, picks how many tree tokens to verify (SIZE_MAP).
Execution is decentralised: each actor is a separate MLP that sees only its own observation (width_obs / size_obs),
and at inference the two actors run alone. Training is centralised: one critic sees the full observation
[mode flag | width_obs | size_obs]. The agents act in turns (one agent per environment step, mode flag says whose
turn) and share one reward, the measured throughput of the cycle. Optimisation is MaskablePPO with MAPPO details
(per-agent advantage normalisation, value normalisation); action masks expose only the acting agent's actions.
"""
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import random # Import random for sampling
import time # Make sure time is imported
from collections import deque
try:
    from ..model.ea_model import EaModel
    from ..model.kv_cache import initialize_past_key_values
    from ..model.utils import *
except:
    # Assuming 'eagle' is the fallback path you intend
    from eagle.model.ea_model import EaModel
    from eagle.model.kv_cache import initialize_past_key_values
    from eagle.model.utils import *
import json
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.running_mean_std import RunningMeanStd
import re
import argparse
import wandb
from wandb.integration.sb3 import WandbCallback

torch.set_float32_matmul_precision("high")

parser = argparse.ArgumentParser(description="hello rl")

parser.add_argument(
    "--base_model_path",
    type=str,
    default="meta-llama/Llama-3.1-8B-Instruct",
    help="Path or HuggingFace hub name for the base model."
)
parser.add_argument(
    "--ea_model_path",
    type=str,
    default="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    help="Path or HuggingFace hub name for the EA model."
)
parser.add_argument(
    "--data_dir",
    type=str,
    default="./eagle/data",
    help="Base directory for the datasets."
)
parser.add_argument(
    "--rl_checkpoint_path",
    type=str,
    default="",
    help="Path to an existing RL checkpoint zip file to resume training."
)
# =================================================================

parser.add_argument("--n_steps", type=int, default=128)
parser.add_argument("--gamma", type=float, default=1.0,
                    help="Discount per decision. Episodes are one draft-verify cycle, so 1.0 (undiscounted) "
                         "avoids biasing the policy toward ending the cycle early.")
parser.add_argument("--no_per_agent_adv_norm", action="store_true",
                    help="Disable per-agent (width / size) advantage normalisation; use SB3's global one instead.")
parser.add_argument("--no_value_norm", action="store_true",
                    help="Disable MAPPO-style running normalisation of the critic's value targets.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--n_epochs", type=int, default=1)
parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate for the optimizer.")
parser.add_argument("--total_timesteps", type=int, default=256, help="Total number of timesteps for training.")
parser.add_argument("--warmup_timesteps", type=int, default=10, help="Number of warmup timesteps for the learning rate schedule.")
parser.add_argument("--eval_freq", type=int, default=10000, help="Frequency (in timesteps) to run evaluation.")
parser.add_argument("--save_path", type=str, default="./")
parser.add_argument("--ent_coef", type=float, default=0)
parser.add_argument("--ent_coef_end", type=float, default=None,
                    help="If set, linearly anneal ent_coef from --ent_coef to --ent_coef_end over training.")
parser.add_argument("--reward_mode", type=str, default="ratio", choices=["ratio", "smdp"],
                    help="ratio: (AL+1)/(T*100); smdp: Dinkelbach average-reward (AL+1) - v_bar*T targeting global tok/s.")
parser.add_argument("--rich_width_obs", action="store_true",
                    help="Append 6 probability/DDD summary features to width_obs (103 -> 109 dims; auto-detected at eval).")
parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function loss coefficient in the PPO objective.")
parser.add_argument("--freeze_actor_steps", type=int, default=0,
                    help="Freeze the actor networks for this many timesteps so the value network can warm up.")
parser.add_argument("--warmstart_ddd_steps", type=int, default=0,
                    help="Collect this many env steps under DDD before PPO and BC-pretrain width/size/critic on them.")
parser.add_argument("--freeze_width_steps", type=int, default=0,
                    help="LtD-style stage-1: freeze the width actor for this many timesteps while size+critic train on top of DDD, then unfreeze.")
parser.add_argument("--freeze_size_after_width_steps", type=int, default=0,
                    help="LtD-style stage-2: after width unfreezes, freeze the size actor for this many timesteps so width trains against stationary size before joint MAPPO.")
parser.add_argument("--clip_range", type=float, default=0.2, help="PPO clipping parameter for the policy ratio.")
parser.add_argument("--clip_range_vf", type=float, default=None, help="PPO clipping parameter for the value function.")
parser.add_argument("--dataset_train", type=str, default="humaneval")
parser.add_argument("--n_val", type=int, default=32, help="Prompts held out (fixed seed) for validation.")
parser.add_argument('--width_pi_arch', type=int, nargs='+', default=[128, 64],
                    help="Width actor MLP architecture. Example: --width_pi_arch 128 64")
parser.add_argument('--size_pi_arch', type=int, nargs='+', default=[1024, 256],
                    help="Size actor MLP architecture. Example: --size_pi_arch 1024 256")
parser.add_argument('--vf_arch', type=int, nargs='+', default=[128, 128, 64],
                    help="Centralized critic MLP architecture. Example: --vf_arch 128 128 64")
parser.add_argument("--max_depth", type=int, default=-1)
parser.add_argument("--beam_width", type=int, default=10, help="Per-parent expansion count K for EA forward.")
parser.add_argument("--total_tokens", type=int, default=200, help="Used only for model initialisation; total tokens are chosen by the size policy at runtime.")
parser.add_argument("--device_map", type=str, default=None, help="e.g. auto: shard the base model across the visible GPUs (large models such as Qwen3-30B-A3B).")
parser.add_argument("--torch_dtype", type=str, default="float16", help="float16 (default) or bfloat16 (e.g. gpt-oss).")
parser.add_argument("--val_at_start", action="store_true",
                    help="Run validation at step 0 with the default EAGLE-3 tree (depth 8, top-k 10, 60 tokens) plus the "
                         "fixed-policy reachability check, and log it to wandb.")
parser.add_argument("--no_decision_cost", action="store_true",
                    help="Do not charge the agents' decision cost (inference's CUDA-graphed obs + actor work) in the reward time.")
parser.add_argument("--no_reasoning", action="store_true", help="gpt-oss (harmony): prefill an empty analysis message so the model answers directly in the final channel.")
parser.add_argument("--no_system", action="store_true", help="No system prompt in training prompts (DeepSeek-R1 distills).")
parser.add_argument("--use_reference", action="store_true",
                    help="Build input_ids from prompt+reference instead of prompt-only.")
parser.add_argument("--no_pipeline", action="store_true",
                    help="Sequential width policy: each layer's width is decided from that layer's own scores and waited on (no one-layer-ahead overlap) in training, validation and evaluation.")
parser.add_argument("--width_map", type=int, nargs="+", default=list(range(0, 101, 10)), help="Width actions (nodes to expand; 0 = stop). Old checkpoints: 0 10 20 30 40 50.")
parser.add_argument("--size_map", type=int, nargs="+", default=[25, 50, 60, 75, 100, 125, 150, 175, 200], help="Size actions (tokens to verify, <= 512). Old 8-size checkpoints: 25 50 75 100 125 150 175 200.")
parser.add_argument("--warmstart_width", type=int, default=0, help="Target expansion width for DDD warmstart (0 -> args.beam_width).")
parser.add_argument("--warmstart_size", type=int, default=60, help="Target verify budget for DDD warmstart.")
parser.add_argument("--warmstart_ddd_x", type=float, default=-0.3, help="DDD logsumexp stop threshold for warmstart.")
parser.add_argument("--no_fast_sys", action="store_true", help="Disable fast_sys (zero-copy verify + NumPy tree mask + Static-KV draft graph) during training/val.")
args = parser.parse_args()

H_MAP    = tuple(args.width_map)                  # width actions (default 0 = stop, 10..100): index → nodes to expand; must match cnets.topK_genrate
SIZE_MAP = tuple(args.size_map)                   # size actions:  index → total tokens to verify
assert max(SIZE_MAP) <= 512, "size actions must be <= 512"

# Observation / action space dimensions
WIDTH_OBS_DIM = 109 if args.rich_width_obs else 103   # 50 cumul + 50 local + 3 scalars (+ 6 prob/DDD summaries if rich)
SIZE_TOP_SCORES = 200 if max(SIZE_MAP) <= 200 else max(SIZE_MAP)  # covers all budgets in SIZE_MAP
# top-N tree scores (sorted, zero-padded) + tree depth + sequence length
# + expected accepted draft tokens for each budget in SIZE_MAP
SIZE_OBS_DIM  = SIZE_TOP_SCORES + 2 + len(SIZE_MAP)
# Full obs seen by the centralized critic: [mode_flag | width_obs | size_obs]
FULL_OBS_DIM  = 1 + WIDTH_OBS_DIM + SIZE_OBS_DIM  # 314
# Unified action space must cover both width (4) and size (3) actions
SIZE_K_MAX    = max(len(H_MAP), len(SIZE_MAP))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mlp(in_dim: int, arch: list) -> tuple:
    """Build a Sequential ReLU MLP. Returns (network, output_dim)."""
    layers = []
    prev = in_dim
    for h in arch:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    return nn.Sequential(*layers), prev


class _DummyMlpExtractor(nn.Module):
    """Placeholder so SB3 helper methods that reference mlp_extractor don't crash."""
    latent_dim_pi = 1
    latent_dim_vf = 1

    def forward(self, x):
        return x, x

    def set_training_mode(self, mode: bool):
        self.train(mode)


# ---------------------------------------------------------------------------
# Joint actor-critic policy
# ---------------------------------------------------------------------------

class JointActorCriticPolicy(MaskableActorCriticPolicy):
    """
    MAPPO-style CTDE policy: two decentralised actor MLPs (width_net, size_net) + one centralised critic.

    Width actor  — small MLP, runs at every tree-expansion step.
                   Receives width_obs (WIDTH_OBS_DIM = 103).  Action space: Discrete(len(H_MAP)).
    Size actor   — larger MLP, runs once per draft-verify cycle.
                   Receives size_obs (SIZE_OBS_DIM = 202 + len(SIZE_MAP)).  Action space: Discrete(len(SIZE_MAP)).
    Critic       — training only; sees the full obs (FULL_OBS_DIM) always, regardless of mode.

    The obs vector passed by the env is always:
        [mode_flag (1) | width_obs (WIDTH_OBS_DIM) | size_obs (SIZE_OBS_DIM)] = FULL_OBS_DIM.
    Action masks provided by the env restrict to the appropriate sub-space.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        width_pi_arch=(128, 64),
        size_pi_arch=(1024, 256),
        critic_vf_arch=(128, 128, 64),
        **kwargs,
    ):
        # Store arches before super().__init__ calls _build
        self._width_pi_arch = list(width_pi_arch)
        self._size_pi_arch  = list(size_pi_arch)
        self._critic_vf_arch = list(critic_vf_arch)
        # Discard any net_arch kwarg so SB3 doesn't try to build its own networks
        kwargs.pop("net_arch", None)
        super().__init__(observation_space, action_space, lr_schedule,
                         net_arch=[], **kwargs)

    def _build_mlp_extractor(self) -> None:
        # Overridden to prevent SB3 from building its own MlpExtractor.
        self.mlp_extractor = _DummyMlpExtractor()

    def _build(self, lr_schedule) -> None:
        # Build feature extractor (FlattenExtractor by default — passes obs through unchanged)
        self._build_mlp_extractor()

        # Width actor
        self.width_net, w_out = _make_mlp(WIDTH_OBS_DIM, self._width_pi_arch)
        self.width_action_head = nn.Linear(w_out, len(H_MAP))

        # Size actor
        self.size_net, s_out = _make_mlp(SIZE_OBS_DIM, self._size_pi_arch)
        self.size_action_head = nn.Linear(s_out, len(SIZE_MAP))

        # Centralized critic. It predicts values in normalised return space; ret_mean / ret_std
        # (maintained by MAPPO.collect_rollouts) map them back for GAE. Identity if value norm is off.
        self.critic_net, c_out = _make_mlp(FULL_OBS_DIM, self._critic_vf_arch)
        self.value_net = nn.Linear(c_out, 1)
        self.register_buffer("ret_mean", torch.zeros(1))
        self.register_buffer("ret_std",  torch.ones(1))

        # Masked categorical distribution
        self.action_dist = MaskableCategoricalDistribution(self.action_space.n)

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _compute_logits(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample logits over the unified Discrete(SIZE_K_MAX) action space.
        Width-mode samples get logits for actions 0..len(H_MAP)-1; the rest are left 0
        (they will be masked to -inf by the masked distribution anyway).
        Size-mode samples get logits for actions 0..len(SIZE_MAP)-1.
        """
        # VecNormalize also normalises the mode flag: mode 0 -> <= 0, mode 1 -> > 0.
        # .long() on the normalised value never yields 1, so route on its sign.
        mode       = (features[:, 0] > 0).long()    # [B]
        width_obs  = features[:, 1 : 1 + WIDTH_OBS_DIM]
        size_obs   = features[:, 1 + WIDTH_OBS_DIM :]

        batch_size = features.shape[0]
        logits = features.new_zeros(batch_size, self.action_space.n)

        width_idx = (mode == 0).nonzero(as_tuple=True)[0]
        size_idx  = (mode == 1).nonzero(as_tuple=True)[0]

        if len(width_idx) > 0:
            w_logits = self.width_action_head(self.width_net(width_obs[width_idx]))
            logits[width_idx, : len(H_MAP)] = w_logits

        if len(size_idx) > 0:
            s_logits = self.size_action_head(self.size_net(size_obs[size_idx]))
            logits[size_idx, :len(SIZE_MAP)] = s_logits

        return logits

    def _compute_values(self, features: torch.Tensor) -> torch.Tensor:
        """Critic output in normalised return space."""
        return self.value_net(self.critic_net(features))

    def _denorm_values(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.ret_std + self.ret_mean

    # -----------------------------------------------------------------------
    # Public SB3 interface
    # -----------------------------------------------------------------------

    def forward(self, obs, deterministic: bool = False, action_masks=None):
        features = self.extract_features(obs)
        logits   = self._compute_logits(features)
        values   = self._denorm_values(self._compute_values(features))  # raw scale, used for GAE

        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)

        actions  = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions  = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions, action_masks=None):
        features = self.extract_features(obs)
        logits   = self._compute_logits(features)
        # Normalised scale: only used by train(), whose returns / old_values MAPPO has normalised.
        values   = self._compute_values(features)

        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)

        log_prob = distribution.log_prob(actions)
        entropy  = distribution.entropy()
        return values, log_prob, entropy

    def predict_values(self, obs):
        features = self.extract_features(obs)
        return self._denorm_values(self._compute_values(features))


# ---------------------------------------------------------------------------
# MAPPO training loop
# ---------------------------------------------------------------------------

def _is_size_step(obs) -> np.ndarray:
    """Mode flag (index 0) is > 0 for size steps, normalised or not."""
    return obs[..., 0] > 0


class MAPPO(MaskablePPO):
    """
    MaskablePPO with the MAPPO training details for the turn-based width / size agents:
      - per-agent advantage normalisation (size steps are a small fraction of the batch,
        so a global normalisation lets the width agent's scale dominate);
      - value normalisation: the critic regresses running-normalised returns;
      - per-agent rollout and post-update diagnostics under mappo_width/*, mappo_size/*
        (and return-normalisation stats under mappo_overall/*).
    """

    def __init__(self, *args, per_agent_adv_norm=True, value_norm=True, **kwargs):
        self.per_agent_adv_norm = per_agent_adv_norm
        self.value_norm = value_norm
        self.ret_rms = RunningMeanStd(shape=())
        if per_agent_adv_norm:
            kwargs["normalize_advantage"] = False
        super().__init__(*args, **kwargs)

    def collect_rollouts(self, *args, **kwargs) -> bool:
        ok = super().collect_rollouts(*args, **kwargs)
        if not ok:
            return ok
        buf = self.rollout_buffer  # arrays are [n_steps, n_envs, ...] until the first get()
        is_size = _is_size_step(buf.observations)
        self._log_rollout_stats(buf, is_size)

        if self.per_agent_adv_norm:
            for m in (~is_size, is_size):
                if m.sum() > 1:
                    a = buf.advantages[m]
                    buf.advantages[m] = (a - a.mean()) / (a.std() + 1e-8)

        if self.value_norm:
            # Returns / values were computed in raw scale; move them (and the critic's
            # denormaliser for the next rollout) to the updated normalised scale.
            self.ret_rms.update(buf.returns.flatten())
            mean = float(self.ret_rms.mean)
            std  = float(np.sqrt(self.ret_rms.var + 1e-8))
            buf.returns = ((buf.returns - mean) / std).astype(np.float32)
            buf.values  = ((buf.values  - mean) / std).astype(np.float32)
            self.policy.ret_mean.fill_(mean)
            self.policy.ret_std.fill_(std)
            self.logger.record("mappo_overall/ret_mean", mean)
            self.logger.record("mappo_overall/ret_std", std)
        return ok

    def _log_rollout_stats(self, buf, is_size):
        if is_size.any():  # mean cycle reward (only size steps are rewarded): throughput / 100
            self.logger.record("train/reward_mean", float(buf.rewards[is_size].mean()))
        for name, m, amap in (("width", ~is_size, H_MAP), ("size", is_size, SIZE_MAP)):
            n = int(m.sum())
            self.logger.record(f"mappo_{name}/frac_steps", n / m.size)
            if n == 0:
                continue
            acts = buf.actions[m].astype(np.int64).flatten()
            counts = np.bincount(acts, minlength=len(amap))[:len(amap)]
            for a, c in zip(amap, counts):
                self.logger.record(f"mappo_{name}/pct_{a}", 100.0 * c / n)
            self.logger.record(f"mappo_{name}/adv_mean", float(buf.advantages[m].mean()))
            self.logger.record(f"mappo_{name}/adv_std", float(buf.advantages[m].std()))
            self.logger.record(f"mappo_{name}/value_mean", float(buf.values[m].mean()))

    def train(self) -> None:
        if args.ent_coef_end is not None:
            self.ent_coef = args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * self._current_progress_remaining
            self.logger.record("train/ent_coef", float(self.ent_coef))
        super().train()
        self._log_update_stats()

    @torch.no_grad()
    def _log_update_stats(self):
        """Per-agent KL / clip fraction / entropy / value error of the updated policy on this rollout."""
        clip_range = self.clip_range(self._current_progress_remaining)
        for data in self.rollout_buffer.get(batch_size=None):
            actions = data.actions.long().flatten()
            values, log_prob, entropy = self.policy.evaluate_actions(
                data.observations, actions, action_masks=data.action_masks)
            log_ratio = log_prob - data.old_log_prob
            ratio = torch.exp(log_ratio)
            is_size = _is_size_step(data.observations)
            for name, m in (("width", ~is_size), ("size", is_size)):
                if m.sum() == 0:
                    continue
                self.logger.record(f"mappo_{name}/approx_kl", float(((ratio[m] - 1) - log_ratio[m]).mean()))
                self.logger.record(f"mappo_{name}/clip_frac", float(((ratio[m] - 1).abs() > clip_range).float().mean()))
                self.logger.record(f"mappo_{name}/entropy", float(entropy[m].mean()))
                self.logger.record(f"mappo_{name}/value_mse", float(((values.flatten()[m] - data.returns[m]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Policy wrapper for inference inside eagenerate (width only)
# ---------------------------------------------------------------------------

class _GraphedActor(torch.nn.Module):
    """One joint-policy actor (net + head) with VecNormalize obs normalisation, replayed via a
    CUDA graph -- same scheme as rl_width._PolicyWrapper. Call capture(dev) before forward(),
    which returns the action index."""

    def __init__(self, net, head, obs_rms, obs_slice, n_actions):
        super().__init__()
        self.net           = net
        self.head          = head
        self.obs_dim       = obs_slice.stop - obs_slice.start
        self.action_counts = [0] * n_actions
        if obs_rms is not None:
            self.register_buffer("obs_mean", torch.tensor(obs_rms.mean[obs_slice], dtype=torch.float32))
            self.register_buffer("obs_var",  torch.tensor(obs_rms.var[obs_slice],  dtype=torch.float32))
        else:
            self.obs_mean = self.obs_var = None
        self._graph      = None
        self._static_obs = None
        self._static_out = None

    def _run(self, obs):
        if self.obs_mean is not None:
            obs = torch.clamp(
                (obs.float() - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8),
                -10.0, 10.0,
            )
        return self.head(self.net(obs.float())).argmax(dim=-1)

    def capture(self, dev):
        self._stream = torch.cuda.Stream(device=dev, priority=-1)
        self._ready  = torch.cuda.Event()
        self._done   = torch.cuda.Event()
        self.use_side_stream = False  # single-stream fused graph is ~0.7% faster than cross-stream event sync on H100
        self._static_obs = torch.zeros(1, self.obs_dim, dtype=torch.float32, device=dev)
        with torch.cuda.stream(self._stream):
            for _ in range(3):
                self._run(self._static_obs)
        torch.cuda.synchronize(dev)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._stream):
            self._static_out = self._run(self._static_obs)
        self._host_out = torch.empty(self._static_out.shape, dtype=self._static_out.dtype).pin_memory()

    def forward(self, obs) -> int:
        self._static_obs.copy_(obs)
        self._graph.replay()
        action = int(self._static_out.item())
        self.action_counts[action] += 1
        return action

    def launch(self, obs) -> None:
        """Queue the actor on a dedicated high-priority CUDA stream for true GPU overlap."""
        if self.use_side_stream:
            cur = torch.cuda.current_stream(obs.device)
            self._ready.record(cur)
            self._stream.wait_event(self._ready)
            obs.record_stream(self._stream)
            with torch.cuda.stream(self._stream):
                self._static_obs.copy_(obs)
                self._graph.replay()
                self._host_out.copy_(self._static_out, non_blocking=True)
                self._done.record(self._stream)
        else:
            self._static_obs.copy_(obs)
            self._graph.replay()
            self._host_out.copy_(self._static_out, non_blocking=True)
            self._done.record()

    def result(self) -> int:
        """Wait only for the policy stream event recorded at launch(), then return the action index."""
        self._done.synchronize()
        action = int(self._host_out[0])
        self.action_counts[action] += 1
        return action

    # Fused width obs, identical to eagle/model/ea_model.py load_rl_joint_model's actor (what
    # evaluation uses): the obs is built from the layer's raw scores inside the CUDA graph.
    def _capture_scores(self, n):
        rich = (self.obs_dim == 109)
        N, dev = (50 if rich else (self.obs_dim - 3) // 2), self._static_scalars.device
        scores = torch.zeros(n, dtype=torch.float32, device=dev)
        local  = torch.zeros(n, dtype=torch.float32, device=dev)
        def build():
            m = min(N, n)
            obs = torch.zeros(1, self.obs_dim, dtype=torch.float32, device=dev)
            top_s = torch.topk(scores, m).values
            top_l = torch.topk(local, m).values
            obs[0, :m]              = top_s
            obs[0, N:N + m]         = top_l
            obs[0, 2 * N:2 * N + 3] = self._static_scalars
            if rich:
                k10 = min(10, m)
                p_s = top_s.exp()
                obs[0, 2 * N + 3] = p_s[0]
                obs[0, 2 * N + 4] = p_s[:k10].sum()
                obs[0, 2 * N + 5] = p_s.sum()
                obs[0, 2 * N + 6] = torch.logsumexp(top_s[:k10], 0)
                obs[0, 2 * N + 7] = top_s[0] - top_s[k10 - 1]
                obs[0, 2 * N + 8] = top_l[:k10].exp().mean()
            return self._run(obs)
        with torch.cuda.stream(self._stream):
            for _ in range(3):
                build()
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._stream):
            out = build()
        self._score_graphs[n] = (graph, scores, local, out)

    def capture_scores(self, dev, sizes):
        self._scalars_pins   = [torch.zeros(3, dtype=torch.float32).pin_memory() for _ in range(2)]
        self._scalars_nps    = [p.numpy() for p in self._scalars_pins]
        self._scalars_slot   = 0
        self._static_scalars = torch.zeros(3, dtype=torch.float32, device=dev)
        self._score_graphs   = {}
        for n in sizes:
            self._capture_scores(n)

    def launch_scores(self, scores, local, scalars):
        """launch() that builds the obs inside the graph from the layer's raw scores on self._stream."""
        if scores.numel() not in self._score_graphs:
            self._capture_scores(scores.numel())
        graph, s_buf, l_buf, out = self._score_graphs[scores.numel()]
        slot = self._scalars_slot
        self._scalars_slot ^= 1
        self._scalars_nps[slot][:] = scalars
        if self.use_side_stream:
            cur = torch.cuda.current_stream(scores.device)
            self._ready.record(cur)
            self._stream.wait_event(self._ready)
            scores.record_stream(self._stream)
            local.record_stream(self._stream)
            with torch.cuda.stream(self._stream):
                s_buf.copy_(scores.reshape(-1))
                l_buf.copy_(local.reshape(-1))
                self._static_scalars.copy_(self._scalars_pins[slot], non_blocking=True)
                graph.replay()
                self._host_out.copy_(out, non_blocking=True)
                self._done.record(self._stream)
        else:
            s_buf.copy_(scores.reshape(-1))
            l_buf.copy_(local.reshape(-1))
            self._static_scalars.copy_(self._scalars_pins[slot], non_blocking=True)
            graph.replay()
            self._host_out.copy_(out, non_blocking=True)
            self._done.record()

    def capture_size_obs(self, dev, size_map):
        self.top_n = SIZE_TOP_SCORES
        self._size_top_buf = torch.zeros(SIZE_TOP_SCORES, dtype=torch.float32, device=dev)
        self._size_scalars_pin = torch.zeros(3, dtype=torch.float32).pin_memory()
        self._size_scalars_np  = self._size_scalars_pin.numpy()
        self._size_scalars     = torch.zeros(3, dtype=torch.float32, device=dev)
        self._size_smap_idx  = torch.tensor([min(T - 1, SIZE_TOP_SCORES - 1) for T in size_map], dtype=torch.long, device=dev)
        self._size_arange200 = torch.arange(SIZE_TOP_SCORES, dtype=torch.float32, device=dev)
        self._size_zero200   = torch.zeros(SIZE_TOP_SCORES, dtype=torch.float32, device=dev)
        def build():
            mask = self._size_arange200 < self._size_scalars[2]
            clean_top = torch.where(mask, self._size_top_buf, self._size_zero200)
            exp_vals  = torch.where(mask, self._size_top_buf.exp(), self._size_zero200)
            obs = torch.cat([
                clean_top,
                self._size_scalars[:2],
                torch.cumsum(exp_vals, 0).index_select(0, self._size_smap_idx),
            ]).unsqueeze(0)
            return self._run(obs)
        with torch.cuda.stream(self._stream):
            for _ in range(3):
                build()
        torch.cuda.synchronize(dev)
        self._size_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._size_graph, stream=self._stream):
            self._size_out = build()

    def run_top200(self, top_vals, n, cnet_step, initial_len_posi) -> int:
        if n == SIZE_TOP_SCORES:
            self._size_top_buf.copy_(top_vals)
        else:
            self._size_top_buf[:n].copy_(top_vals)
        self._size_scalars_np[:] = (cnet_step, initial_len_posi, n)
        self._size_scalars.copy_(self._size_scalars_pin, non_blocking=True)
        self._size_graph.replay()
        action = int(self._size_out.item())
        self.action_counts[action] += 1
        return action


class _PolicyWrapper(_GraphedActor):
    """Width actor for topK_genrate: 103-dim width obs [1, 103] -> H_MAP index, like rl_width."""

    def __init__(self, joint_policy, obs_rms):
        # obs_rms covers the full 314-dim obs; width obs is at indices 1:104
        super().__init__(joint_policy.width_net, joint_policy.width_action_head, obs_rms,
                         slice(1, 1 + WIDTH_OBS_DIM), len(H_MAP))

    def forward(self, obs) -> int:
        return H_MAP[super().forward(obs)]

    def result(self) -> int:
        return H_MAP[super().result()]


class _SizePolicyWrapper(_GraphedActor):
    """Size actor for topK_genrate: 210-dim size obs [1, 210] -> total_tokens."""

    def __init__(self, joint_policy, obs_rms):
        # size obs occupies indices [1+WIDTH_OBS_DIM : FULL_OBS_DIM] = [104:314]
        super().__init__(joint_policy.size_net, joint_policy.size_action_head, obs_rms,
                         slice(1 + WIDTH_OBS_DIM, FULL_OBS_DIM), len(SIZE_MAP))

    def forward(self, obs) -> int:
        return SIZE_MAP[super().forward(obs)]

    def run_top200(self, top_vals, n, cnet_step, initial_len_posi) -> int:
        return SIZE_MAP[super().run_top200(top_vals, n, cnet_step, initial_len_posi)]


def adawm_schedule(initial_lr: float, warmup_steps: int, total_timesteps: int):
    def func(progress_remaining: float) -> float:
        current_timesteps = total_timesteps * (1 - progress_remaining)
        if current_timesteps < warmup_steps:
            return initial_lr * (current_timesteps / warmup_steps) if warmup_steps > 0 else initial_lr
        else:
            decay_progress = (current_timesteps - warmup_steps) / (total_timesteps - warmup_steps) if (total_timesteps - warmup_steps) > 0 else 1.0
            return initial_lr * (1 - decay_progress)
    return func

class CustomTensorboardCallback(BaseCallback):
    def __init__(self, verbose=0, save_freq=args.eval_freq, save_path=args.save_path, model=None, val_ids_list=None, vec_norm=None):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.last_saved_timestep = 0
        self.ea_model = model
        self.val_ids_list = val_ids_list
        self.vec_norm = vec_norm
        self._val_steps = []
        self._action_pct_history      = [[] for _ in range(len(H_MAP))]
        self._size_action_pct_history = [[] for _ in range(len(SIZE_MAP))]

    def _on_training_start(self) -> None:
        if args.warmstart_ddd_steps > 0 and args.freeze_width_steps > 0 and self.num_timesteps < args.freeze_width_steps:
            if self.vec_norm is not None:
                self.vec_norm.training = False
        if (args.val_at_start or args.warmstart_ddd_steps > 0) and not args.rl_checkpoint_path:
            self._run_validation()

    @torch.no_grad()
    def _run_validation(self):
        if self.ea_model is None or not self.val_ids_list:
            return

        ea_model = self.ea_model
        device   = next(ea_model.parameters()).device

        # Save ea_layer state
        saved_dyn_width_ffn = ea_model.dyn_width_ffn
        saved_dyn_size_ffn  = getattr(ea_model, 'dyn_size_ffn', None)
        saved_top_k         = ea_model.ea_layer.top_k
        saved_depth         = ea_model.ea_layer.depth
        saved_total_tokens  = ea_model.ea_layer.total_tokens
        # Validation can run mid-cycle: give eagenerate its own KV cache (it allocates one when
        # these attributes are absent) and restore the env's base/draft KV + draft tree mask after,
        # so the interrupted cycle doesn't verify against validation's leftover cache.
        _kv_attrs = ("past_key_values", "past_key_values_data", "current_length_data")
        saved_kv = {a: getattr(ea_model, a) for a in _kv_attrs if hasattr(ea_model, a)}
        for a in saved_kv:
            delattr(ea_model, a)
        saved_stable_kv = getattr(ea_model.ea_layer, "stable_kv", None)
        saved_ea_tree_mask = getattr(ea_model.ea_layer, "tree_mask", None)

        if self.num_timesteps > 0 or args.warmstart_ddd_steps > 0:
            obs_rms = self.vec_norm.obs_rms if self.vec_norm is not None else None
            width_wrapper = _PolicyWrapper(self.model.policy, obs_rms).to(device).eval()
            size_wrapper  = _SizePolicyWrapper(self.model.policy, obs_rms).to(device).eval()
            width_wrapper.capture(device)
            width_wrapper.capture_scores(device, sorted({args.beam_width} | {k * k for k in H_MAP if k} | {k for k in H_MAP if k}))  # as evaluation
            size_wrapper.capture(device)
            size_wrapper.capture_size_obs(device, SIZE_MAP)
            ea_model.dyn_width_ffn = width_wrapper
            ea_model.dyn_size_ffn  = size_wrapper
        else:
            width_wrapper = None
            size_wrapper = None
            ea_model.dyn_width_ffn         = None
            ea_model.dyn_size_ffn          = None
            ea_model.ea_layer.top_k        = 10
            ea_model.ea_layer.depth        = 8
            ea_model.ea_layer.total_tokens = 60

        is_llama3 = "<|eot_id|>" in ea_model.tokenizer.get_vocab()  # as the eval scripts (llama3chat only)
        try:
            total_new_tokens = 0
            total_wall_time  = 0.0
            for input_ids in self.val_ids_list:
                torch.cuda.synchronize()
                t0 = time.time()
                _, new_token, _, _, _ = ea_model.eagenerate(
                    input_ids.clone().to(device),
                    temperature=0.0,
                    max_new_tokens=512,  # as evaluation
                    log=True,
                    is_llama3=is_llama3,
                    pre_len=True,
                )
                torch.cuda.synchronize()
                total_wall_time  += time.time() - t0
                total_new_tokens += int(new_token)

            if self.num_timesteps == 0 and args.warmstart_ddd_steps == 0:
                # Reachability check: a fixed policy asking for the reference tree (width 10,
                # 8 layers, 60 tokens) via the policy path at validation settings, with the
                # same host syncs as the real actors.
                class _FixedWidth:
                    def launch(self, obs):
                        self.cnet_step = obs[0, 100].to("cpu", non_blocking=True)
                        self.done = torch.cuda.Event()
                        self.done.record()
                    def result(self):
                        self.done.synchronize()
                        return 10 if int(self.cnet_step) + 1 < 8 else 0
                    def __call__(self, obs):  # --no_pipeline: width for the current layer
                        return 10 if int(obs[0, 100]) < 8 else 0
                ea_model.dyn_width_ffn         = _FixedWidth()
                ea_model.dyn_size_ffn          = lambda obs: (obs[0, 0].item(), 60)[1]
                ea_model.ea_layer.top_k        = saved_top_k
                ea_model.ea_layer.depth        = saved_depth
                ea_model.ea_layer.total_tokens = saved_total_tokens
                check_tokens, check_wall = 0, 0.0
                for input_ids in self.val_ids_list:
                    torch.cuda.synchronize()
                    t0 = time.time()
                    _, new_token, _, _, _ = ea_model.eagenerate(
                        input_ids.clone().to(device), temperature=0.0, max_new_tokens=512,
                        log=True, is_llama3=is_llama3, pre_len=True,
                    )
                    torch.cuda.synchronize()
                    check_wall   += time.time() - t0
                    check_tokens += int(new_token)
                print(f"[Val check] fixed policy (width 10, 8 layers, 60 tokens), top_k={saved_top_k}: "
                      f"{check_tokens / check_wall:.2f} tok/s vs reference "
                      f"{total_new_tokens / total_wall_time:.2f} tok/s")
        finally:
            ea_model.dyn_width_ffn         = saved_dyn_width_ffn
            ea_model.dyn_size_ffn          = saved_dyn_size_ffn
            ea_model.ea_layer.top_k        = saved_top_k
            ea_model.ea_layer.depth        = saved_depth
            ea_model.ea_layer.total_tokens = saved_total_tokens
            for a in _kv_attrs:
                if hasattr(ea_model, a):
                    delattr(ea_model, a)
            for a, v in saved_kv.items():
                setattr(ea_model, a, v)
            ea_model.ea_layer.stable_kv = saved_stable_kv
            ea_model.ea_layer.tree_mask = saved_ea_tree_mask
            self.model.env.venv.envs[0].finished_overall_generation = True

        width_counts = width_wrapper.action_counts if width_wrapper is not None else [0] * len(H_MAP)
        size_counts  = size_wrapper.action_counts  if size_wrapper  is not None else [0] * len(SIZE_MAP)
        total_width  = sum(width_counts)
        total_size   = sum(size_counts)
        tokens_per_s_raw   = total_new_tokens / total_wall_time if total_wall_time > 0 else 0.0

        self._val_steps.append(self.num_timesteps)
        for i in range(len(H_MAP)):
            self._action_pct_history[i].append(
                100.0 * width_counts[i] / total_width if total_width > 0 else 0.0
            )
        for i in range(len(SIZE_MAP)):
            self._size_action_pct_history[i].append(
                100.0 * size_counts[i] / total_size if total_size > 0 else 0.0
            )
        wandb.log({
            "val/tokens_per_s_raw":   tokens_per_s_raw,
            "val/width_action_percentages": wandb.plot.line_series(
                xs=[self._val_steps] * len(H_MAP),
                ys=self._action_pct_history,
                keys=[f"K={k}" for k in H_MAP],
                title="Val Width Action Percentages (%)",
                xname="timestep",
            ),
            "val/size_action_percentages": wandb.plot.line_series(
                xs=[self._val_steps] * len(SIZE_MAP),
                ys=self._size_action_pct_history,
                keys=[f"T={t}" for t in SIZE_MAP],
                title="Val Size Action Percentages (%)",
                xname="timestep",
            ),
        }, step=self.num_timesteps)
        if self.verbose > 0:
            print(f"[Val @ {self.num_timesteps}] "
                  f"tokens/s_raw={tokens_per_s_raw:.2f} "
                  f"({total_new_tokens} tokens, wall={total_wall_time:.2f}s)")
        if self.num_timesteps > 0 or args.warmstart_ddd_steps > 0:
            ckpt_path = os.path.join(self.save_path, f"ppo_speculative_decoder_controller_step_{self.num_timesteps}")
            self.model.save(ckpt_path)
            if self.vec_norm is not None:
                self.vec_norm.save(ckpt_path + "_vecnorm.pkl")
            import pickle
            _env0 = self.model.env.venv.envs[0]
            with open(ckpt_path + "_mappo_state.pkl", "wb") as _f:
                pickle.dump({
                    "ret_rms": self.model.ret_rms,
                    "smdp_buf": list(getattr(_env0, "_smdp_buf", [])),
                }, _f)
            if self.verbose > 0:
                print(f"Checkpoint saved to {ckpt_path}")

    def _on_rollout_end(self) -> None:
        if args.freeze_actor_steps > 0:
            freeze = self.num_timesteps < args.freeze_actor_steps
            actor_params = (
                list(self.model.policy.width_net.parameters()) +
                list(self.model.policy.width_action_head.parameters()) +
                list(self.model.policy.size_net.parameters()) +
                list(self.model.policy.size_action_head.parameters())
            )
            for p in actor_params:
                p.requires_grad_(not freeze)
            if self.verbose > 0:
                if freeze:
                    print(f"[{self.num_timesteps}] Actors frozen — value network warming up.")
                else:
                    print(f"[{self.num_timesteps}] Actors unfrozen — joint training begins.")
        elif args.freeze_width_steps > 0 or args.freeze_size_after_width_steps > 0:
            w_params = (
                list(self.model.policy.width_net.parameters()) +
                list(self.model.policy.width_action_head.parameters())
            )
            s_params = (
                list(self.model.policy.size_net.parameters()) +
                list(self.model.policy.size_action_head.parameters())
            )
            t = self.num_timesteps
            w_freeze = t < args.freeze_width_steps
            s_freeze = (not w_freeze) and (t < args.freeze_width_steps + args.freeze_size_after_width_steps)
            for p in w_params:
                p.requires_grad_(not w_freeze)
            for p in s_params:
                p.requires_grad_(not s_freeze)
            # Keep VecNormalize obs_rms frozen while the warmstarted width actor is frozen so
            # its DDD decision boundary does not drift during Stage 1.
            if self.vec_norm is not None and args.warmstart_ddd_steps > 0:
                self.vec_norm.training = not w_freeze
            if self.verbose > 0:
                stage = ("stage-1 size RL (width + obs_rms frozen)" if w_freeze else
                         "stage-2 width RL (size frozen)" if s_freeze else
                         "stage-3 joint MAPPO")
                if w_freeze or s_freeze or t < args.freeze_width_steps + args.freeze_size_after_width_steps + args.n_steps:
                    print(f"[{t}] {stage}.")

    def _on_step(self) -> bool:
        if (self.num_timesteps - self.last_saved_timestep) >= self.save_freq:
            self.last_saved_timestep = self.num_timesteps
            self._run_validation()

        if "infos" in self.locals and self.locals["infos"]:
            for info in self.locals["infos"]:
                log_data = {}

                if "token_right" in info:
                    log_data["custom/token_right"] = info["token_right"]
                if "t_draft" in info:
                    log_data["custom/t_draft"] = info["t_draft"]
                if "base_reward" in info:
                    log_data["custom/base_reward"] = info["base_reward"]
                if "total_token_chosen_action" in info:
                    log_data["custom/total_token_chosen_action"] = info["total_token_chosen_action"]
                if "depth_chosen" in info:
                    log_data["custom/random_depth"] = info["depth_chosen"]
                if "current_seq_len" in info:
                    log_data["custom/current_seq_len"] = info["current_seq_len"]
                if "reward_current_step" in info:
                    log_data["custom/reward_current_step"] = info["reward_current_step"]

                if log_data:
                    wandb.log(log_data, step=self.num_timesteps)

        return True

class SpeculativeDecodingEnv(gym.Env):
    metadata = {'render_modes': [], 'render_fps': 4}

    def __init__(self, model, logits_processor, input_ids_list):
        super(SpeculativeDecodingEnv, self).__init__()

        self.model = model
        self.device = next(model.ea_layer.parameters()).device  # draft-side tensors live with the EAGLE layer (last GPU when sharded; same device otherwise)
        self.input_ids_list = [torch.tensor(ids, dtype=torch.long, device=self.device) for ids in input_ids_list]
        if not self.input_ids_list:
            raise ValueError("input_ids_list cannot be empty.")

        self.current_input_ids = None
        self.logits_processor = logits_processor
        self.finished_overall_generation = True

        # Unified action space: Discrete(SIZE_K_MAX).
        # Width steps use H_MAP indices; size steps use SIZE_MAP indices.
        # Action masks discriminate between the two.
        self.action_space = spaces.Discrete(SIZE_K_MAX)

        # Obs: [mode_flag (1) | width_obs (103) | size_obs (210)] = 314
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(FULL_OBS_DIM,), dtype=np.float32
        )

        # mode: 0 = width (drafting), 1 = size (verification budget selection)
        self.mode = 0

        self.current_episode_rewards = []
        # Current layer state (updated each width step)
        self.current_layer_scores = None
        self.current_layer_local_scores = None
        self.current_ea_out_hidden = None
        self.current_ea_topk_draft_ids = None
        self.current_layer_fan_out = None
        self.current_tree_mask_for_topk_loop = None
        # Width chosen at the previous width step, applied at this one (one layer ahead).
        self.pending_k = None
        # Rolling window of (accepted_tokens, cycle_time) for Dinkelbach/SMDP reward (--reward_mode smdp)
        self._smdp_buf = deque(maxlen=500)

    # -----------------------------------------------------------------------
    # Observation helpers
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _get_obs_width(self) -> np.ndarray:
        """103-dim width observation (+ 6 prob/DDD summaries when --rich_width_obs; matches _capture_scores)."""
        N = 50
        n = self.current_layer_scores.numel()
        m = min(N, n)
        top_s = torch.topk(self.current_layer_scores.float(), m).values
        top_l = torch.topk(self.current_layer_local_scores.float(), m).values
        sorted_cumul = top_s if m == N else torch.cat([top_s, top_s.new_zeros(N - m)])
        sorted_local = top_l if m == N else torch.cat([top_l, top_l.new_zeros(N - m)])
        parts = [
            sorted_cumul,
            sorted_local,
            sorted_cumul.new_tensor([
                float(self.cnet_step),
                float(self.len_posi_for_topk_loop),
                float(self.total_candidates),
            ]),
        ]
        if args.rich_width_obs:
            k10 = min(10, m)
            p_s = top_s.exp()
            parts.append(torch.stack([
                p_s[0],
                p_s[:k10].sum(),
                p_s.sum(),
                torch.logsumexp(top_s[:k10], 0),
                top_s[0] - top_s[k10 - 1],
                top_l[:k10].exp().mean(),
            ]))
        return torch.cat(parts).cpu().numpy()

    @torch.no_grad()
    def _get_obs_size(self) -> np.ndarray:
        """210-dim size observation (same layout as topK_genrate): top-200 cumulative tree
        scores (sorted, zero-padded), tree depth, sequence length, then for each budget T in
        SIZE_MAP the sum of exp(score) over the top-T candidates (all of them if fewer): the
        draft model's expected number of accepted draft tokens when verifying T."""
        obs = np.zeros(SIZE_OBS_DIM, dtype=np.float32)
        if self.scores_list:
            scores = torch.cat([s.reshape(-1) for s in self.scores_list]).float()
            top = torch.topk(scores, min(SIZE_TOP_SCORES, scores.numel())).values.cpu().numpy()
            obs[:top.size] = top
            csum = np.cumsum(np.exp(top))
            obs[SIZE_TOP_SCORES + 2:] = csum[[min(T, top.size) - 1 for T in SIZE_MAP]]
        obs[SIZE_TOP_SCORES]     = self.cnet_step                     # tree depth
        obs[SIZE_TOP_SCORES + 1] = self.current_input_ids.shape[1]    # sequence length
        return obs

    def _get_obs(self) -> np.ndarray:
        """Full 314-dim obs: [mode_flag | width_obs | size_obs]."""
        mode_arr  = np.array([float(self.mode)], dtype=np.float32)
        width_obs = self._get_obs_width()
        size_obs  = self._get_obs_size()
        return np.concatenate([mode_arr, width_obs, size_obs])

    def action_masks(self) -> np.ndarray:
        """Return boolean action mask for MaskablePPO."""
        mask = np.zeros(SIZE_K_MAX, dtype=bool)
        if self.mode == 0:
            # Width actions pick the NEXT layer's width. After this step's expansion with
            # pending_k the layer holds pending_k**2 nodes; on the last layer only "stop" is valid.
            last_layer = self.cnet_step + 1 >= self.model.ea_layer.depth
            for i, k in enumerate(H_MAP):
                mask[i] = (k == 0) or (not last_layer and k <= self.pending_k ** 2)
                if args.no_pipeline:  # width for this layer: at most its node count
                    mask[i] = (k == 0) or k <= self.current_layer_scores.numel()
        else:
            mask[:len(SIZE_MAP)] = True  # size actions
        return mask

    def _get_info(self):
        info = {"message": "No additional info",
                "current_input_ids_length": self.current_input_ids.shape[1] if self.current_input_ids is not None else 0,
                "cnet_step": self.cnet_step,
                "mode": self.mode,
               }
        return info

    # -----------------------------------------------------------------------
    # Tree initialisation helpers
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _prepare_for_next_topk_cycle(self, accepted_hidden_state_base, next_token_sampled):
        # Cycle time is the sum of CUDA-event intervals around the work topK_genrate/eagenerate also
        # do, so the env's own syncs and obs building between steps (which would serialise the
        # layers that inference pipelines) are not counted
        self.time = 0
        _ev0 = torch.cuda.Event(enable_timing=True); _ev0.record()

        input_ids_extended = torch.cat(
            (self.current_input_ids, next_token_sampled.to(self.current_input_ids.device)), dim=1
        )
        self.current_sample_token_for_topk = input_ids_extended[:, -1]

        self.scores_list = []
        self.ss_token_list = []

        prefix_ids = input_ids_extended[:, 1:]
        self.len_posi_for_topk_loop = prefix_ids.shape[1]

        self.model.ea_layer.reset()

        K = self.model.ea_layer.top_k

        # Run EA on prefix to get layer-1 candidates
        if hasattr(self.model.ea_layer, "stable_kv") and self.model.ea_layer.stable_kv is not None:
            kv_len = self.model.ea_layer.stable_kv[0][0].shape[2]
            remaining_ids = prefix_ids[:, kv_len:]
            if remaining_ids.shape[1] > 0:
                out_hidden, past_key_values_ealayer = self.model.ea_layer(
                    accepted_hidden_state_base,
                    input_ids=remaining_ids,
                    past_key_values=self.model.ea_layer.stable_kv, use_cache=True
                )
            else:
                self.model.ea_layer.stable_kv = None
                out_hidden, past_key_values_ealayer = self.model.ea_layer(
                    accepted_hidden_state_base,
                    input_ids=prefix_ids, use_cache=True
                )
        else:
            out_hidden, past_key_values_ealayer = self.model.ea_layer(
                accepted_hidden_state_base,
                input_ids=prefix_ids, use_cache=True
            )

        self.model.ea_layer.stable_kv = past_key_values_ealayer
        self.current_past_key_values_ealayer = past_key_values_ealayer

        last_hidden_ea_layer = out_hidden[:, -1]  # [1, H]
        last_headout = self.model.ea_layer.lm_head(self.model.ea_layer.norm(last_hidden_ea_layer))
        last_p = self.model.ea_layer.logsoftmax(last_headout)
        top = torch.topk(last_p, K, dim=-1)
        topk_index, topk_p = top.indices, top.values  # [1, K]

        layer1_scores = topk_p[0]  # [K]

        self.scores_list.append(layer1_scores[None])
        self.flat_parents_list = [torch.zeros(K, dtype=torch.long, device=layer1_scores.device)]
        self.total_candidates = K
        if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
            self.ss_token_list.append(topk_index)
            self.current_ea_topk_draft_ids = topk_index[0]  # [K]
        else:
            self.ss_token_list.append(topk_index + self.model.ea_layer.d2t[topk_index])
            self.current_ea_topk_draft_ids = topk_index[0]  # [K] draft vocab indices

        self.current_ea_out_hidden = last_hidden_ea_layer[None].repeat(1, K, 1)  # [1, K, H]
        self.current_layer_fan_out = 1
        self.current_layer_scores = layer1_scores
        self.current_layer_local_scores = layer1_scores
        self.current_tree_mask_for_topk_loop = None

        self.cnet_step = 0
        self.pending_k = K  # first expansion has no earlier decision; same default as topK_genrate
        self.mode = 0  # always start each cycle in width mode
        self.decision_pending = False

        # Mirror topK_genrate's Static-KV CUDA-Graphed draft step so training reward matches fast inference
        dg = getattr(self.model.ea_layer, "_draft_graph", None) if getattr(self.model.ea_layer, "use_draft_graph", False) else None
        self._dg_active = False
        self._dg_tree_anc = None
        if dg is not None:
            _L0 = past_key_values_ealayer[0][0].shape[2]
            if _L0 < dg["max_kv"]:
                dg["k_buf"][:, :, :_L0, :].copy_(past_key_values_ealayer[0][0])
                dg["v_buf"][:, :, :_L0, :].copy_(past_key_values_ealayer[0][1])
                self._dg_L0 = _L0
                self._dg_cur_kv = _L0
                self._dg_active = True

        _ev1 = torch.cuda.Event(enable_timing=True); _ev1.record(); _ev1.synchronize()
        self.time += _ev0.elapsed_time(_ev1) / 1000.0

    # -----------------------------------------------------------------------
    # Gym interface
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.finished_overall_generation:
            self.current_episode_rewards = []

            _current_input_ids_tensor = random.choice(self.input_ids_list)
            self.current_input_ids = _current_input_ids_tensor.clone().to(self.device)
            self.input_len = self.current_input_ids.shape[1]

            self.model.ea_layer.reset_kv()

            if hasattr(self.model, "past_key_values") and self.model.past_key_values is not None:
                reset_past_key_values(self.model.past_key_values)
                self.past_key_values = self.model.past_key_values
                self.past_key_values_data = self.model.past_key_values_data
                self.current_length_data = self.model.current_length_data
                self.current_length_data.zero_()
            else:
                (self.past_key_values, self.past_key_values_data, self.current_length_data) = initialize_past_key_values(
                    self.model.base_model, max_length=2048
                )
                self.model.past_key_values = self.past_key_values
                self.model.past_key_values_data = self.past_key_values_data
                self.model.current_length_data = self.current_length_data

            reset_tree_mode(self.model)

            outputs, orig, hidden_states = self.model(
                self.current_input_ids, past_key_values=self.past_key_values, output_orig=True
            )
            if self.model.use_eagle3:
                ea_device = self.model.ea_layer.lm_head.weight.device
                if outputs["hidden_states"][0].device != ea_device:
                    outputs["hidden_states"] = [x.to(ea_device) for x in outputs["hidden_states"]]
                hidden_states = torch.cat(outputs["hidden_states"], dim=-1)
            next_token_sampled = torch.argmax(orig[:, -1])[None, None]

            self.current_length_data.fill_(self.current_input_ids.shape[1])
            self.new_token_count = 0
            torch.cuda.synchronize()
            self._prepare_for_next_topk_cycle(hidden_states, next_token_sampled)
            self.finished_overall_generation = False
        else:
            self._prepare_for_next_topk_cycle(self.accepted_hidden_state_base_for_next_topk, self.next_token_sampled_for_next_topk)

        # The agent decides at every depth, as topK_genrate launches the width policy from
        # cnet_step 0 (layer 0 itself is expanded at top_k, pending_k's default)
        return self._get_obs(), self._get_info()

    @torch.no_grad()
    def step(self, action):
        # Stop checks as evaluation's eagenerate: the <|eot_id|> check only for Llama-3 (is_llama3)
        if not hasattr(self, "_stop_token_id"):
            _tok = self.model.tokenizer
            self._stop_token_id = (_tok.convert_tokens_to_ids("<|eot_id|>")
                                   if _tok and "<|eot_id|>" in _tok.get_vocab() else -1)
        stop_token_id = self._stop_token_id

        self.base_reward = 0
        reward = 0
        terminated = False
        truncated = False
        info = {}

        # ------------------------------------------------------------------
        # WIDTH step (mode == 0): decide how many nodes to expand
        # ------------------------------------------------------------------
        # One layer ahead (matches topK_genrate's launch()/result()): this step expands a layer
        # with the width chosen at the previous width step, and `action` picks the next
        # layer's width (0 = stop after this layer).
        if self.mode == 0:
            k = self.pending_k
            self.pending_k = H_MAP[int(action)]
            if args.no_pipeline:
                k = self.pending_k  # sequential: `action` is this layer's width
            depth_reached = (self.cnet_step >= self.model.ea_layer.depth)

            dt = getattr(self, "decision_timers", None)
            if args.no_pipeline and k == 0 and dt is not None:  # cost of the stop decision
                _ev0 = torch.cuda.Event(enable_timing=True); _ev0.record()
                dt["width"].launch_scores(self.current_layer_scores, self.current_layer_local_scores,
                                          (self.cnet_step, self.len_posi_for_topk_loop, self.total_candidates))
                dt["width"].result()
                _ev1 = torch.cuda.Event(enable_timing=True); _ev1.record(); _ev1.synchronize()
                self.time += _ev0.elapsed_time(_ev1) / 1000.0

            if k > 0 and not depth_reached:
                # ----- expand tree by one layer -----
                _ev0 = torch.cuda.Event(enable_timing=True); _ev0.record()

                # Decision cost: the width decision inference makes here (topK_genrate's one-ahead
                # result()/launch() through the same CUDA-graphed actor); its output is discarded,
                # the action used is SB3's `action`
                dt = getattr(self, "decision_timers", None)
                if dt is not None and args.no_pipeline:  # decide this layer's width and wait, then expand
                    dt["width"].launch_scores(self.current_layer_scores, self.current_layer_local_scores,
                                              (self.cnet_step, self.len_posi_for_topk_loop, self.total_candidates))
                    dt["width"].result()
                elif dt is not None:
                    if self.decision_pending:
                        dt["width"].result()
                        self.decision_pending = False
                    if self.cnet_step < self.model.ea_layer.depth - 1:
                        dt["width"].launch_scores(self.current_layer_scores, self.current_layer_local_scores,
                                                  (self.cnet_step, self.len_posi_for_topk_loop, self.total_candidates))
                        self.decision_pending = True

                n_curr = self.current_layer_scores.shape[0]
                k = min(k, n_curr)  # as topK_genrate: widths < top_k can leave fewer nodes than the next width
                sel_idx        = torch.topk(self.current_layer_scores, k, dim=-1).indices  # [k]
                parent_in_prev = sel_idx // self.current_layer_fan_out                      # [k]
                next_ea_hidden = self.current_ea_out_hidden[:, parent_in_prev]              # [1, k, H]

                draft_ids_sel = self.current_ea_topk_draft_ids.view(-1)[sel_idx]  # [k]
                if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
                    next_ea_ids = draft_ids_sel[None]
                else:
                    next_ea_ids = (draft_ids_sel + self.model.ea_layer.d2t[draft_ids_sel])[None]

                dg = getattr(self.model.ea_layer, "_draft_graph", None)
                if getattr(self, "_dg_active", False) and dg is not None and (k in dg["per_k"]) and (self._dg_cur_kv + k <= dg["max_kv"]):
                    B = next(_b for _b in dg["kv_buckets"] if _b >= self._dg_cur_kv + k)
                    in_h, in_ids, in_pos, in_widx, in_mask = dg["per_k"][k]
                    in_mask[:, :, :, :self._dg_L0].fill_(True)
                    in_mask[:, :, :, self._dg_cur_kv:B].fill_(False)
                    if self._dg_tree_anc is not None:
                        inherited_b = self._dg_tree_anc[:, :, parent_in_prev, :]
                        in_mask[:, :, :, self._dg_L0:self._dg_cur_kv].copy_(inherited_b)
                        self._dg_tree_anc = torch.cat([inherited_b, dg["eye_bool"][k]], dim=3)
                    else:
                        self._dg_tree_anc = dg["eye_bool"][k]
                    in_mask[:, :, :, self._dg_cur_kv:self._dg_cur_kv + k].copy_(dg["eye_bool"][k])

                    in_h.copy_(next_ea_hidden)
                    in_ids.copy_(next_ea_ids)
                    in_pos.fill_(self.len_posi_for_topk_loop)
                    in_widx.copy_(dg["arange_kv"][self._dg_cur_kv:self._dg_cur_kv + k])

                    g, g_h, g_i, g_v = dg["graphs"][(k, B)]
                    g.replay()
                    out_hidden = g_h.clone()
                    topk_index = g_i.clone()
                    topk_p = g_v.clone()
                    self._dg_cur_kv += k
                    self.len_posi_for_topk_loop += 1
                else:
                    if getattr(self, "_dg_active", False) and dg is not None:
                        self.current_past_key_values_ealayer = (
                            (dg["k_buf"][:, :, :self._dg_cur_kv, :].clone(),
                             dg["v_buf"][:, :, :self._dg_cur_kv, :].clone()),
                        )
                        self.current_tree_mask_for_topk_loop = (
                            self._dg_tree_anc.float() if self._dg_tree_anc is not None else None
                        )
                        self._dg_active = False

                    if self.current_tree_mask_for_topk_loop is None:
                        new_tree_mask = torch.eye(k, device=self.device)[None, None]
                    else:
                        new_tree_mask = torch.cat(
                            [self.current_tree_mask_for_topk_loop[:, :, parent_in_prev],
                             torch.eye(k, device=self.device)[None, None]], dim=3)
                    self.current_tree_mask_for_topk_loop = new_tree_mask

                    self.model.ea_layer.tree_mask = new_tree_mask
                    pos_ids = self.len_posi_for_topk_loop + torch.zeros(k, device=self.device, dtype=torch.long)

                    out_hidden, new_past_kv = self.model.ea_layer(
                        next_ea_hidden, input_ids=next_ea_ids,
                        past_key_values=self.current_past_key_values_ealayer,
                        position_ids=pos_ids, use_cache=True,
                    )
                    self.len_posi_for_topk_loop += 1
                    self.current_past_key_values_ealayer = new_past_kv

                    last_headout = self.model.ea_layer.lm_head(self.model.ea_layer.norm(out_hidden[0]))
                    last_p = self.model.ea_layer.logsoftmax(last_headout)  # [k, vocab]
                    top = torch.topk(last_p, k, dim=-1)
                    topk_index, topk_p = top.indices, top.values           # [k, k] each

                parent_scores = self.current_layer_scores[sel_idx]  # [k]
                cu_scores     = topk_p + parent_scores[:, None]     # [k, k]

                if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
                    self.ss_token_list.append(topk_index)
                else:
                    self.ss_token_list.append(topk_index + self.model.ea_layer.d2t[topk_index])
                self.scores_list.append(cu_scores)

                sel_abs = self.total_candidates - n_curr + 1 + sel_idx  # [k] 1-indexed
                self.flat_parents_list.append(sel_abs.repeat_interleave(k))
                self.total_candidates += k * k

                self.current_layer_scores       = cu_scores.view(-1)   # [k²]
                self.current_layer_local_scores = topk_p.view(-1)      # [k²]
                self.current_ea_out_hidden      = out_hidden            # [1, k, H]
                self.current_ea_topk_draft_ids  = topk_index           # [k, k]
                self.current_layer_fan_out      = k
                self.cnet_step += 1

                _ev1 = torch.cuda.Event(enable_timing=True); _ev1.record(); _ev1.synchronize()
                self.time += _ev0.elapsed_time(_ev1) / 1000.0

            if self.pending_k == 0 or self.cnet_step >= self.model.ea_layer.depth:
                # No next layer → switch to size mode; otherwise stay in width mode
                self.mode = 1

            info = self._get_info()
            info.update({
                'token_right': 0.0,
                't_draft': self.time,
                'base_reward': 0.0,
                'action': action,
                'current_seq_len': self.current_input_ids.shape[1] if self.current_input_ids is not None else 0,
                'reward_current_step': 0.0,
            })
            return self._get_obs(), 0.0, False, False, info

        # ------------------------------------------------------------------
        # SIZE step (mode == 1): choose total_tokens and run verification
        # ------------------------------------------------------------------
        else:
            _ev0 = torch.cuda.Event(enable_timing=True); _ev0.record()

            # Decision cost: matches cnets.topK_genrate (single scores_cat + topk + fused size graph)
            _scores_cat_list = torch.cat([s.reshape(-1) for s in self.scores_list])
            _top_indices = None
            dt = getattr(self, "decision_timers", None)
            if dt is not None:
                if self.decision_pending:
                    dt["width"].result()
                    self.decision_pending = False
                _n = min(_scores_cat_list.shape[0], SIZE_TOP_SCORES)
                _top = torch.topk(_scores_cat_list, _n)
                _top_vals, _top_indices = _top.values.float(), _top.indices
                dt["size"].run_top200(_top_vals, _n, self.cnet_step, self.current_input_ids.shape[1])

            total_tokens = SIZE_MAP[int(action)]

            _ss_token_cat_list = torch.cat([s.reshape(-1) for s in self.ss_token_list])

            _actual_total_tokens = min(_ss_token_cat_list.shape[0], total_tokens)

            if _top_indices is not None and _actual_total_tokens <= _top_indices.shape[0]:
                top_scores_indices_sorted = torch.sort(_top_indices[:_actual_total_tokens]).values
            else:
                top_scores_indices        = torch.topk(_scores_cat_list, _actual_total_tokens, dim=-1).indices
                top_scores_indices_sorted = torch.sort(top_scores_indices).values

            _draft_tokens_flat = _ss_token_cat_list[top_scores_indices_sorted]
            self.finalized_draft_tokens = torch.cat(
                (self.current_sample_token_for_topk.to(self.device), _draft_tokens_flat), dim=0
            ).unsqueeze(0)

            _flat_parents       = torch.cat(self.flat_parents_list, dim=0)
            _draft_parents_flat = _flat_parents[top_scores_indices_sorted].long()

            _mask_index = torch.searchsorted(top_scores_indices_sorted, _draft_parents_flat - 1, right=False)
            _mask_index[_draft_parents_flat == 0] = -1
            _mask_index = _mask_index + 1

            if getattr(self.model.ea_layer, "fast_tree_finalization", False):
                _mask_index_list_local = _mask_index.cpu().numpy().tolist()
                _n1 = _actual_total_tokens + 1
                _tm_np = np.zeros((_n1, _n1), dtype=np.bool_)
                _tm_np[:, 0] = True
                _diag = np.arange(_n1)
                _tm_np[_diag, _diag] = True
                for i in range(_actual_total_tokens):
                    _tm_np[i + 1] |= _tm_np[_mask_index_list_local[i]]
                _tp_np = _tm_np.sum(axis=1, dtype=np.int64) - 1
                self.finalized_tree_mask = torch.from_numpy(_tm_np)[None, None]
                self.finalized_tree_position_ids = torch.from_numpy(_tp_np)
                max_depth_int = int(_tp_np.max()) + 1
                position_ids_list = _tp_np.tolist()
            else:
                _mask_index_list_local = _mask_index.tolist()
                _tree_mask_bool = torch.eye(_actual_total_tokens + 1).bool()
                _tree_mask_bool[:, 0] = True
                for i in range(_actual_total_tokens):
                    _tree_mask_bool[i + 1].add_(_tree_mask_bool[_mask_index_list_local[i]])
                self.finalized_tree_mask         = _tree_mask_bool.float()[None, None]
                self.finalized_tree_position_ids = torch.sum(_tree_mask_bool, dim=1) - 1
                max_depth_int = int(torch.max(self.finalized_tree_position_ids).item()) + 1
                position_ids_list = self.finalized_tree_position_ids.tolist()

            noleaf_set = set(_mask_index_list_local)
            noleaf_num = len(noleaf_set) - 1
            leaf_num   = _actual_total_tokens - noleaf_num

            retrieve_indices = [[-1] * max_depth_int for _ in range(leaf_num)]

            rid = 0
            for i in range(_actual_total_tokens + 1):
                if i not in noleaf_set:
                    cid   = i
                    depth = position_ids_list[i]
                    for j in reversed(range(depth + 1)):
                        retrieve_indices[rid][j] = cid
                        cid = _mask_index_list_local[cid - 1]
                    rid += 1

            if self.logits_processor is not None:
                maxitem = _actual_total_tokens + 5

                def custom_sort(lst):
                    return [lst[i] if lst[i] >= 0 else maxitem for i in range(len(lst))]

                retrieve_indices = sorted(retrieve_indices, key=custom_sort)

            retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
            del _mask_index, _mask_index_list_local, noleaf_set, noleaf_num, leaf_num, max_depth_int, rid

            self.finalized_retrieve_indices = retrieve_indices

            # --- Main model verification ---
            self.model.base_model.model.tree_mask = self.finalized_tree_mask.to(self.device, non_blocking=True)
            _final_drafts = self.finalized_draft_tokens.to(self.device)
            _fast_greedy = getattr(self.model, "fast_sys", False) and (self.logits_processor is None)

            logits_verify, hidden_state_new_verify, _ = tree_decoding(
                self.model, _final_drafts, self.past_key_values,
                self.finalized_tree_position_ids.to(self.device, non_blocking=True),
                self.current_input_ids,
                self.finalized_retrieve_indices.to(self.device, non_blocking=True),
                greedy=_fast_greedy,
            )

            # --- Evaluate posterior ---
            padding_verify           = (torch.zeros(1, 1, dtype=torch.long, device=self.device) - 1)
            draft_tokens_padded_verify = torch.cat((_final_drafts, padding_verify), dim=1)
            _candidates_verify       = draft_tokens_padded_verify[0, self.finalized_retrieve_indices]

            best_candidate_idx, accept_length, sample_p = evaluate_posterior(
                logits_verify, _candidates_verify, self.logits_processor,
                retrieve_indices=(self.finalized_retrieve_indices if _fast_greedy else None),
            )
            self.accept_length = accept_length

            # --- Update main state ---
            prev_input_len           = self.current_input_ids.shape[1]
            accepted_tokens_sequence = _candidates_verify[best_candidate_idx, :self.accept_length + 1]
            self.current_input_ids   = torch.cat(
                (self.current_input_ids, accepted_tokens_sequence.unsqueeze(0).to(self.current_input_ids.device)), dim=-1
            )

            select_indices = (
                self.finalized_retrieve_indices[best_candidate_idx, : self.accept_length + 1] + prev_input_len
            )
            for past_key_values_data in self.past_key_values_data:
                tgt = past_key_values_data[..., select_indices.to(past_key_values_data.device), :]
                dst = past_key_values_data[..., prev_input_len : prev_input_len + tgt.shape[-2], :]
                dst.copy_(tgt, non_blocking=True)
            self.current_length_data.fill_(self.current_input_ids.shape[1])
            self.new_token_count += accepted_tokens_sequence.shape[0]

            # --- Prepare for next cycle ---
            accepted_hidden_state_base_for_next_topk = hidden_state_new_verify[
                :, self.finalized_retrieve_indices[best_candidate_idx, : self.accept_length + 1]
            ]
            next_token_sampled_for_next_topk        = torch.argmax(sample_p)[None, None]
            self.accepted_hidden_state_base_for_next_topk = accepted_hidden_state_base_for_next_topk
            self.next_token_sampled_for_next_topk         = next_token_sampled_for_next_topk

            # stop checks sync on the generated ids, as eagenerate's do every cycle
            if stop_token_id != -1 and stop_token_id in self.current_input_ids[0, self.input_len:].tolist():
                self.finished_overall_generation = True
            if self.model.tokenizer and self.model.tokenizer.eos_token_id in self.current_input_ids[0, self.input_len:].tolist():
                self.finished_overall_generation = True
            # eagenerate's limits at evaluation (max_new_tokens=512, max_length=2048 - total_tokens - 10)
            if self.current_input_ids.shape[1] > 2048 - self.model.ea_layer.total_tokens - 10:
                self.finished_overall_generation = True
            if self.new_token_count > 512:
                self.finished_overall_generation = True

            # timed through the KV-cache update, hidden-state gather and stop checks, which
            # inference also pays every cycle
            _ev1 = torch.cuda.Event(enable_timing=True); _ev1.record(); _ev1.synchronize()
            self.time += _ev0.elapsed_time(_ev1) / 1000.0

            acc = float(self.accept_length + 1)
            if args.reward_mode == "smdp":
                # Dinkelbach / average-reward SMDP: (AL+1) - v_bar * T, where v_bar is the
                # rolling global throughput E[AL+1]/E[T] over recent cycles. Optimal policy
                # maximizes global tokens/s rather than unweighted mean of per-cycle rates.
                if self._smdp_buf:
                    v_bar = sum(a for a, _ in self._smdp_buf) / max(sum(t for _, t in self._smdp_buf), 1e-9)
                    reward = acc - v_bar * self.time
                else:
                    reward = 0.0
                self._smdp_buf.append((acc, self.time))
            else:
                reward = acc / (self.time * 100)
            self.base_reward = reward
            self.current_episode_rewards.append(reward)
            terminated = True

            info = self._get_info()
            info.update({
                'token_right': float(self.accept_length + 1),
                't_draft': self.time,
                'base_reward': self.base_reward,
                'total_token_chosen_action': total_tokens,
                'action': action,
                'current_seq_len': self.current_input_ids.shape[1] if self.current_input_ids is not None else 0,
                'reward_current_step': reward,
            })

            if self.current_episode_rewards:
                info['avg_episode_reward_per_step'] = self.current_episode_rewards

            return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass

def _warmstart_from_ddd(env, vec_norm, model_rl, n_steps: int, device: str) -> None:
    """Collect n_steps under DDD-style teacher (S={5,7,9,...}, x=warmstart_ddd_x, k=warmstart_width,
    size=warmstart_size), fit VecNormalize stats on them, and BC-pretrain the width actor (with exact
    1-step-ahead hindsight targets when pipelined), size actor, and critic before PPO starts."""
    import torch.nn.functional as F
    target_w = args.warmstart_width if args.warmstart_width > 0 else args.beam_width
    target_s = args.warmstart_size
    k10_idx = min(range(len(H_MAP)), key=lambda i: (H_MAP[i] == 0, abs(H_MAP[i] - target_w)))
    s60_idx = min(range(len(SIZE_MAP)), key=lambda i: abs(SIZE_MAP[i] - target_s))
    ddd_steps = set(range(5, env.model.ea_layer.depth, 2))
    ddd_x = float(args.warmstart_ddd_x)
    beam_k = int(env.model.ea_layer.top_k)

    raw_obs, modes, acts, bc_valid, rets, cur_idx = [], [], [], [], [], []
    obs = vec_norm.reset()
    t0 = time.time()
    prev_w_idx = None
    for step in range(n_steps):
        mode = env.mode
        is_bc = True
        if mode == 0:
            cstep = env.cnet_step
            sc = env.current_layer_scores.reshape(-1).float()
            beam = torch.topk(sc, min(beam_k, sc.numel())).values
            ddd_stop_now = (cstep + 1 in ddd_steps) and (torch.logsumexp(beam, 0).item() < ddd_x)

            if args.no_pipeline:
                act = 0 if (cstep + 1 >= env.model.ea_layer.depth or ddd_stop_now) else k10_idx
            else:
                # Pipelined mode: the observation at cnet_step = d-1 decides whether to expand layer d.
                # If exact DDD stops at current layer d, retroactively set the previous step's (d-1)
                # hindsight BC label to 0 and stop this rollout cycle right away (exclude this extra
                # layer-d state from width BC since an exact DDD policy would not visit it).
                if ddd_stop_now and prev_w_idx is not None:
                    acts[prev_w_idx] = 0
                    act = 0
                    is_bc = False
                elif cstep + 1 >= env.model.ea_layer.depth:
                    act = 0
                    is_bc = False  # masked to 0 anyway at last_layer
                else:
                    act = k10_idx
        else:
            # Pure DDD verify budget (~60) so SMDP v_bar, ret_rms, and critic are unpolluted.
            act = s60_idx

        idx_now = len(rets)
        raw_obs.append(vec_norm.get_original_obs()[0].copy())
        modes.append(mode)
        acts.append(act)
        bc_valid.append(is_bc)
        cur_idx.append(idx_now)
        rets.append(0.0)
        prev_w_idx = idx_now if (mode == 0 and is_bc) else None

        obs, reward, dones, _ = vec_norm.step(np.array([act], dtype=np.int64))
        if dones[0]:
            r = float(reward[0])
            for idx in cur_idx:
                rets[idx] = r
            cur_idx.clear()
            prev_w_idx = None

    # Drop any incomplete trailing cycle and normalise all obs with the final obs_rms
    valid = len(rets) - len(cur_idx)
    X_raw = np.asarray(raw_obs[:valid], dtype=np.float32)
    X = np.clip((X_raw - vec_norm.obs_rms.mean) / np.sqrt(vec_norm.obs_rms.var + 1e-8), -10.0, 10.0).astype(np.float32)
    M = np.asarray(modes[:valid], dtype=np.int64)
    A = np.asarray(acts[:valid], dtype=np.int64)
    V = np.asarray(bc_valid[:valid], dtype=bool)
    R = np.asarray(rets[:valid], dtype=np.float32)

    if model_rl.value_norm and len(R) > 1:
        model_rl.ret_rms.update(R)
        rmean = float(model_rl.ret_rms.mean)
        rstd  = float(np.sqrt(model_rl.ret_rms.var + 1e-8))
        R_norm = ((R - rmean) / rstd).astype(np.float32)
        model_rl.policy.ret_mean.fill_(rmean)
        model_rl.policy.ret_std.fill_(rstd)
    else:
        R_norm = R

    # Targeted soft distributions: avoid dumping 6-8%/layer probability onto huge k=20..100 widths
    # while keeping logits smooth and well-conditioned for PPO exploration.
    n_w = len(H_MAP)
    n_s = len(SIZE_MAP)
    other_w = max(n_w - 2, 1)
    q_w_stop = torch.full((n_w,), 0.01 / other_w, device=device)
    q_w_stop[0], q_w_stop[k10_idx] = 0.95, 0.04
    q_w_stop /= q_w_stop.sum()
    q_w_k10 = torch.full((n_w,), 0.01 / other_w, device=device)
    q_w_k10[k10_idx], q_w_k10[0] = 0.95, 0.04
    q_w_k10 /= q_w_k10.sum()

    q_s = torch.full((n_s,), 0.02 / max(n_s - 1, 1), device=device)
    q_s[s60_idx] = 0.80
    for nb in (s60_idx - 1, s60_idx + 1):
        if 0 <= nb < n_s:
            q_s[nb] += 0.09
    q_s /= q_s.sum()

    pol = model_rl.policy
    pol.train()
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    Mt = torch.as_tensor(M, device=device)
    At = torch.as_tensor(A, device=device)
    Vt = torch.as_tensor(V, device=device)
    Rt = torch.as_tensor(R_norm, device=device)
    w_mask = (Mt == 0) & Vt
    s_mask = (Mt == 1)

    bs = 256
    for _ in range(60):
        perm = torch.randperm(valid, device=device)
        for i in range(0, valid, bs):
            idx = perm[i:i + bs]
            xb, mb, ab, vb, rb = Xt[idx], Mt[idx], At[idx], Vt[idx], Rt[idx]
            loss = F.mse_loss(pol._compute_values(xb).squeeze(-1), rb)
            wm = (mb == 0) & vb
            if wm.any():
                w_logits = pol.width_action_head(pol.width_net(xb[wm, 1:1 + WIDTH_OBS_DIM]))
                w_tgt = torch.where((ab[wm] == 0).unsqueeze(-1), q_w_stop, q_w_k10)
                loss = loss + -(w_tgt * F.log_softmax(w_logits, dim=-1)).sum(dim=-1).mean()
                loss = loss + 1e-3 * (w_logits ** 2).mean()
            sm = (mb == 1)
            if sm.any():
                s_logits = pol.size_action_head(pol.size_net(xb[sm, 1 + WIDTH_OBS_DIM:]))
                loss = loss + 0.5 * (-(q_s * F.log_softmax(s_logits, dim=-1)).sum(dim=-1).mean())
                loss = loss + 1e-3 * (s_logits ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        w_pred = pol.width_action_head(pol.width_net(Xt[w_mask, 1:1 + WIDTH_OBS_DIM])).argmax(-1)
        w_acc = (w_pred == At[w_mask]).float().mean().item() * 100.0 if w_mask.any() else 0.0
        w_stop_rate = (At[w_mask] == 0).float().mean().item() * 100.0 if w_mask.any() else 0.0
        v_pred = pol._compute_values(Xt).squeeze(-1)
        ev = 1.0 - ((Rt - v_pred).var() / (Rt.var() + 1e-8)).item()
    # Reset PPO optimizer state so BC Adam moments don't carry into PPO
    pol.optimizer = pol.optimizer_class(pol.parameters(), lr=model_rl.lr_schedule(1), **pol.optimizer_kwargs)
    # Warmstart may stop mid-cycle; force a fresh prompt on PPO's initial env.reset().
    env.finished_overall_generation = True
    print(f"[DDD warmstart] {valid} steps ({int(s_mask.sum())} cycles) in {time.time() - t0:.1f}s | "
          f"width BC acc={w_acc:.1f}% (stop_rate={w_stop_rate:.1f}%) | critic EV={ev:.2f} | size anchor={SIZE_MAP[s60_idx]}")


if __name__ == '__main__':
    print(args)

    run = wandb.init(
        project="speculative-decoding-rl",
        config=args,
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
    )

    model = EaModel.from_pretrained(
        base_model_path=args.base_model_path,
        ea_model_path=args.ea_model_path,
        torch_dtype=getattr(torch, args.torch_dtype),
        low_cpu_mem_usage=True,
        depth=args.max_depth,
        top_k=args.beam_width,
        total_token=args.total_tokens,
        use_eagle3=True,
        use_dyn_len=False,
        **({"device_map": args.device_map} if args.device_map else {}),
    )
    if not args.device_map:
        model = model.to("cuda")
    model.eval()
    model.ea_layer.size_map = SIZE_MAP  # size-policy obs budgets used by topK_genrate (validation)
    model.ea_layer.no_pipeline = args.no_pipeline  # topK_genrate's width path in validation
    model.fast_sys = not args.no_fast_sys
    model.ea_layer.fast_tree_finalization = not args.no_fast_sys
    if not args.no_fast_sys and hasattr(model.ea_layer, "enable_draft_graph"):
        model.ea_layer.enable_draft_graph(H_MAP)
    tokenizer = model.get_tokenizer()

    # Load dataset
    input_ids_list = []
    datasets = []
    datasets.append(args.dataset_train)
    for ds1 in datasets:
        dataset_path = os.path.join(args.data_dir, ds1, "question.jsonl")
        with open(dataset_path, "r") as f:
            for index, line in enumerate(f):
                data = json.loads(line)
                messages = [
                    {"role": "system",
                    "content": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."},
                    {"role": "user", "content": data["turns"][0]}
                ]
                if args.no_system:  # as gen_ea_answer_llama3chat.py --no-system (DeepSeek-R1 distills)
                    messages = messages[1:]
                if args.use_reference:
                    messages.append({"role": "assistant", "content": data["reference"][0]})
                    prompt_start = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                    input_ids = tokenizer.encode(prompt_start, add_special_tokens=False, return_tensors="pt")
                    input_ids = input_ids[:, :1748]
                    if index == 0:
                        print(prompt_start)
                elif tokenizer.chat_template is None:  # e.g. Vicuna: same prompt as gen_ea_answer_vicuna.py
                    from fastchat.model import get_conversation_template
                    conv = get_conversation_template("vicuna")
                    conv.append_message(conv.roles[0], data["turns"][0])
                    conv.append_message(conv.roles[1], None)
                    input_ids = tokenizer([conv.get_prompt()], return_tensors="pt").input_ids
                    if input_ids.shape[1] > 1748:
                        continue
                else:
                    prompt_start = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                                 enable_thinking=False)  # Qwen3 (as eval); ignored by others
                    prompt_start = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", prompt_start)  # gpt-oss template stamps today's date; pin it
                    if args.no_reasoning and "# Valid channels:" in prompt_start:  # gpt-oss harmony prompt: skip reasoning
                        prompt_start += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
                    input_ids = tokenizer.encode(prompt_start, add_special_tokens=False, return_tensors="pt")
                    if input_ids.shape[1] > 1748:
                        continue
                input_ids_list.append(input_ids)

    # Split into train / val (fixed seed for reproducibility)
    _rng = random.Random(42)
    _val_indices = set(_rng.sample(range(len(input_ids_list)), min(args.n_val, len(input_ids_list))))
    val_ids_list   = [ids for i, ids in enumerate(input_ids_list) if i in _val_indices]
    train_ids_list = [ids for i, ids in enumerate(input_ids_list) if i not in _val_indices]
    print(f"Dataset split: {len(train_ids_list)} train, {len(val_ids_list)} val prompts")

    # Initialize Environment
    logits_processor = None
    env = SpeculativeDecodingEnv(model, logits_processor, train_ids_list)

    vec_env  = DummyVecEnv([lambda: env])
    vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Policy kwargs for JointActorCriticPolicy
    policy_kwargs = dict(
        width_pi_arch  = args.width_pi_arch,
        size_pi_arch   = args.size_pi_arch,
        critic_vf_arch = args.vf_arch,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    args.warmup_timesteps = 0.01 * args.total_timesteps
    learning_rate_schedule = adawm_schedule(
        args.lr,
        args.warmup_timesteps,
        args.total_timesteps
    )

    if args.rl_checkpoint_path:
        ckpt_base = args.rl_checkpoint_path[:-len(".zip")] if args.rl_checkpoint_path.endswith(".zip") else args.rl_checkpoint_path
        vec_norm = VecNormalize.load(ckpt_base + "_vecnorm.pkl", vec_env)
        model_rl = MAPPO.load(args.rl_checkpoint_path, env=vec_norm, device=device,
                              custom_objects={"learning_rate": learning_rate_schedule, "lr_schedule": learning_rate_schedule})
        state_pkl = ckpt_base + "_mappo_state.pkl"
        if os.path.exists(state_pkl):
            import pickle
            with open(state_pkl, "rb") as _f:
                _st_data = pickle.load(_f)
            if "ret_rms" in _st_data:
                model_rl.ret_rms = _st_data["ret_rms"]
            if "smdp_buf" in _st_data and _st_data["smdp_buf"]:
                env._smdp_buf.clear()
                env._smdp_buf.extend(_st_data["smdp_buf"])
            print(f"Restored MAPPO state (ret_rms + {len(env._smdp_buf)} smdp samples) from {state_pkl}")
        print(f"Resumed from {args.rl_checkpoint_path} at step {model_rl.num_timesteps}")
    else:
        model_rl = MAPPO(
            JointActorCriticPolicy,
            vec_norm,
            policy_kwargs=policy_kwargs,
            verbose=1,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            clip_range=args.clip_range,
            clip_range_vf=args.clip_range_vf,
            vf_coef=args.vf_coef,
            tensorboard_log=os.path.join(args.save_path, "ppo_speculative_tensorboard"),
            device=device,
            ent_coef=args.ent_coef,
            learning_rate=learning_rate_schedule,
            per_agent_adv_norm=not args.no_per_agent_adv_norm,
            value_norm=not args.no_value_norm,
        )

    # Charge the agents' decision cost in the reward: graphed copies of the actors, as inference
    # uses them, run inside the env's timed regions. The graphs read the live policy weights; their
    # cost doesn't depend on the weights or the normalisation stats, so they are captured once.
    if not args.no_decision_cost:
        with torch.no_grad():
            _wt = _PolicyWrapper(model_rl.policy, vec_norm.obs_rms).to(device); _wt.capture(device)
            _wt.capture_scores(device, sorted({args.beam_width} | {k * k for k in H_MAP if k} | {k for k in H_MAP if k}))  # as evaluation
            _st = _SizePolicyWrapper(model_rl.policy, vec_norm.obs_rms).to(device); _st.capture(device)
            _st.capture_size_obs(device, SIZE_MAP)
        env.decision_timers = {"width": _wt, "size": _st}

    if args.warmstart_ddd_steps > 0 and not args.rl_checkpoint_path:
        _warmstart_from_ddd(env, vec_norm, model_rl, args.warmstart_ddd_steps, device)

    custom_tensorboard_callback = CustomTensorboardCallback(
        save_freq=args.eval_freq, model=model, val_ids_list=val_ids_list, vec_norm=vec_norm, verbose=1
    )
    custom_tensorboard_callback.last_saved_timestep = model_rl.num_timesteps
    wandb_callback = WandbCallback(
        gradient_save_freq=0,
        verbose=2,
    )
    callback_list = CallbackList([custom_tensorboard_callback, wandb_callback])
    print("\nStarting RL training with joint width+size policy...")
    model_rl.learn(
        total_timesteps=args.total_timesteps - model_rl.num_timesteps,  # SB3 adds num_timesteps back when not resetting
        reset_num_timesteps=not args.rl_checkpoint_path,
        progress_bar=True,
        callback=callback_list
    )
    print("RL training finished.")
    run.finish()
    final_path = os.path.join(args.save_path, "ppo_joint_width_size_controller")
    model_rl.save(final_path)
    print("Model saved.")
    env.close()
