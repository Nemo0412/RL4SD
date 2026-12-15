import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import random # Import random for sampling
import time # Make sure time is imported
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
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
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--n_epochs", type=int, default=1)
parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate for the optimizer.")
parser.add_argument("--total_timesteps", type=int, default=256, help="Total number of timesteps for training.")
parser.add_argument("--warmup_timesteps", type=int, default=10, help="Number of warmup timesteps for the learning rate schedule.")
parser.add_argument("--eval_freq", type=int, default=10000, help="Frequency (in timesteps) to run evaluation.")
parser.add_argument("--save_path", type=str, default="./")
parser.add_argument("--ent_coef", type=float, default=0)
parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function loss coefficient in the PPO objective.")
parser.add_argument("--freeze_actor_steps", type=int, default=0,
                    help="Freeze the actor (policy_net, action_net, log_std) for this many timesteps "
                         "so the value network can warm up before policy updates begin.")
parser.add_argument("--clip_range", type=float, default=0.2, help="PPO clipping parameter for the policy ratio.")
parser.add_argument("--clip_range_vf", type=float, default=None, help="PPO clipping parameter for the value function. None disables VF clipping (SB3 default).")
parser.add_argument("--dataset_train", type=str, default="humaneval")
parser.add_argument('--pi_arch', type=int, nargs='+', default=[512, 256], help="Policy network (pi) architecture. Example: --pi_arch 512 256")
parser.add_argument('--vf_arch', type=int, nargs='+', default=[1024, 512], help="Value network (vf) architecture. Example: --vf_arch 1024 512")
parser.add_argument("--max_depth", type=int, default=-1)
parser.add_argument("--beam_width", type=int, default=10, help="Per-parent expansion count K (constant beam width for EA forward).")
parser.add_argument("--total_tokens", type=int, default=100, help="Number of tokens sent to target for verification.")
parser.add_argument("--use_reference", action="store_true",
                    help="Build input_ids from prompt+reference (full chat template, "
                         "truncated to 2048 tokens) instead of prompt-only.")
args=parser.parse_args()

H_MAP = (0, 10, 50)  # must match cnets.topK_genrate


class _PolicyWrapper(torch.nn.Module):
    """Wraps a live PPO policy; identical interface to WidthWrapper in ea_model.py."""
    def __init__(self, policy, obs_rms):
        super().__init__()
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net
        self.action_counts = [0] * len(H_MAP)
        if obs_rms is not None:
            self.register_buffer("obs_mean", torch.tensor(obs_rms.mean, dtype=torch.float32))
            self.register_buffer("obs_var",  torch.tensor(obs_rms.var,  dtype=torch.float32))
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
        latent_pi = self.policy_net(obs.float())
        logits    = self.action_net(latent_pi)
        return logits.argmax(dim=-1)

    def capture(self, dev):
        self._static_obs = torch.zeros(1, 103, dtype=torch.float32, device=dev)
        for _ in range(3):
            self._run(self._static_obs)
        torch.cuda.synchronize(dev)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_out = self._run(self._static_obs)

    def forward(self, obs) -> torch.Tensor:
        self._static_obs.copy_(obs)
        self._graph.replay()
        action = int(self._static_out.item())
        self.action_counts[action] += 1
        return action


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
        self._action_pct_history = [[] for _ in range(len(H_MAP))]

    def _on_training_start(self) -> None:
        self._run_validation()

    @torch.no_grad()
    def _run_validation(self):
        if self.ea_model is None or not self.val_ids_list:
            return

        ea_model = self.ea_model
        device   = next(ea_model.parameters()).device

        # Save ea_layer state
        saved_dyn_width_ffn    = ea_model.dyn_width_ffn
        saved_top_k            = ea_model.ea_layer.top_k
        saved_depth            = ea_model.ea_layer.depth
        saved_total_tokens     = ea_model.ea_layer.total_tokens

        if self.num_timesteps > 0:
            obs_rms = self.vec_norm.obs_rms if self.vec_norm is not None else None
            wrapper = _PolicyWrapper(self.model.policy, obs_rms).to(device).eval()
            with torch.no_grad():
                wrapper.capture(device)
            ea_model.dyn_width_ffn = wrapper
        else:
            wrapper = None
            ea_model.dyn_width_ffn         = None
            ea_model.ea_layer.top_k        = 10
            ea_model.ea_layer.depth        = 8
            ea_model.ea_layer.total_tokens = 60

        try:
            total_new_tokens = 0
            total_wall_time  = 0.0
            for input_ids in self.val_ids_list:
                torch.cuda.synchronize()
                t0 = time.time()
                _, new_token, _, _, _ = ea_model.eagenerate(
                    input_ids.clone().to(device),
                    temperature=0.0,
                    max_new_tokens=1024,
                    log=True,
                    is_llama3=True,
                    pre_len=True,
                )
                torch.cuda.synchronize()
                total_wall_time  += time.time() - t0
                total_new_tokens += int(new_token)
        finally:
            ea_model.dyn_width_ffn         = saved_dyn_width_ffn
            ea_model.ea_layer.top_k        = saved_top_k
            ea_model.ea_layer.depth        = saved_depth
            ea_model.ea_layer.total_tokens = saved_total_tokens
            self.model.env.venv.envs[0].finished_overall_generation = True

        action_counts = wrapper.action_counts if wrapper is not None else [0] * len(H_MAP)
        total_actions  = sum(action_counts)
        tokens_per_s_raw   = total_new_tokens / total_wall_time if total_wall_time > 0 else 0.0

        self._val_steps.append(self.num_timesteps)
        for i in range(len(H_MAP)):
            self._action_pct_history[i].append(
                100.0 * action_counts[i] / total_actions if total_actions > 0 else 0.0
            )
        wandb.log({
            "val/tokens_per_s_raw":   tokens_per_s_raw,
            "val/action_percentages": wandb.plot.line_series(
                xs=[self._val_steps] * len(H_MAP),
                ys=self._action_pct_history,
                keys=[f"K={k}" for k in H_MAP],
                title="Val Action Percentages (%)",
                xname="timestep",
            ),
        }, step=self.num_timesteps)
        if self.verbose > 0:
            print(f"[Val @ {self.num_timesteps}] "
                  f"tokens/s_raw={tokens_per_s_raw:.2f} "
                  f"({total_new_tokens} tokens, wall={total_wall_time:.2f}s)")
        if self.num_timesteps > 0:
            ckpt_path = os.path.join(self.save_path, f"ppo_speculative_decoder_controller_step_{self.num_timesteps}")
            self.model.save(ckpt_path)
            if self.vec_norm is not None:
                self.vec_norm.save(ckpt_path + "_vecnorm.pkl")
            if self.verbose > 0:
                print(f"Checkpoint saved to {ckpt_path}")

    def _on_rollout_end(self) -> None:
        if args.freeze_actor_steps <= 0:
            return
        freeze = self.num_timesteps < args.freeze_actor_steps
        actor_params = (
            list(self.model.policy.mlp_extractor.policy_net.parameters()) +
            list(self.model.policy.action_net.parameters())
        )
        if hasattr(self.model.policy, "log_std"):
            actor_params.append(self.model.policy.log_std)
        for p in actor_params:
            p.requires_grad_(not freeze)
        if self.verbose > 0:
            if freeze:
                print(f"[{self.num_timesteps}] Actor frozen — value network warming up.")
            elif any(not p.requires_grad for p in actor_params):
                print(f"[{self.num_timesteps}] Actor unfrozen — joint training begins.")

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
        self.device = next(model.parameters()).device # Get device from model
        self.input_ids_list = [torch.tensor(ids, dtype=torch.long, device=self.device) for ids in input_ids_list] # Move to device
        if not self.input_ids_list:
            raise ValueError("input_ids_list cannot be empty.")
        
        self.current_input_ids = None
        self.logits_processor = logits_processor
        self.finished_overall_generation = True
        self.action_space = spaces.Discrete(len(H_MAP))
        # Obs: 50 sorted cumul log probs + 50 sorted local log probs + 50 sorted parent entropies + cnet_step + len_posi + total_candidates
        self.obs_size = 103
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(self.obs_size,),
                                            dtype=np.float32)
        self.current_episode_rewards = []
        # Current layer state (updated each step)
        self.current_layer_scores = None       # [n] cumulative log probs of nodes in current layer
        self.current_layer_local_scores = None # [n] local (per-token) log probs of nodes in current layer
        self.current_ea_out_hidden = None      # [1, k_prev, H] EA output hidden states
        self.current_ea_topk_draft_ids = None  # [k_prev] or [k_prev, k] draft vocab token IDs
        self.current_layer_fan_out = None      # k_prev (fan-out from previous EA call)
        self.current_tree_mask_for_topk_loop = None

    @torch.no_grad()
    def _get_obs(self):
        N = 50
        dev = self.device

        def _pad_sorted(t):
            s = torch.sort(t.float(), descending=True).values
            if s.shape[0] >= N:
                return s[:N]
            return torch.cat([s, s.new_zeros(N - s.shape[0])])

        sorted_cumul = _pad_sorted(self.current_layer_scores)
        sorted_local = _pad_sorted(self.current_layer_local_scores)

        return torch.cat([
            sorted_cumul,
            sorted_local,
            sorted_cumul.new_tensor([
                float(self.cnet_step),
                float(self.len_posi_for_topk_loop),
                float(self.total_candidates),
            ])
        ]).cpu().numpy()

    def _get_info(self):
        info = {"message": "No additional info",
                "current_input_ids_length": self.current_input_ids.shape[1] if self.current_input_ids is not None else 0,
                "cnet_step": self.cnet_step
               }
        return info

    @torch.no_grad()
    def _prepare_for_next_topk_cycle(self, accepted_hidden_state_base, next_token_sampled):
        self.time = 0
        begin_time = time.time()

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
                # accept_length=-1: kv already covers all tokens; clear stale cache and rerun.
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
        # flat_parents_list[i] stores the 1-indexed parent (0=root) for every candidate in that layer.
        # Layer 1: all K candidates are children of root (index 0).
        self.flat_parents_list = [torch.zeros(K, dtype=torch.long, device=layer1_scores.device)]
        self.total_candidates = K  # running count; used for parent offset and obs
        # Entropy of the single root parent distribution (layer-1 init).
        self.current_parent_entropies = -(last_p.exp() * last_p).sum(dim=-1)  # [1]
        if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
            self.ss_token_list.append(topk_index)
            self.current_ea_topk_draft_ids = topk_index[0]  # [K]
        else:
            self.ss_token_list.append(topk_index + self.model.ea_layer.d2t[topk_index])
            self.current_ea_topk_draft_ids = topk_index[0]  # [K] draft vocab indices

        # Store layer-1 state for step(). All K nodes share the same parent hidden state (root).
        # fan_out=1 so that sel_idx // fan_out = sel_idx, indexing directly into ea_out_hidden.
        self.current_ea_out_hidden = last_hidden_ea_layer[None].repeat(1, K, 1)  # [1, K, H]
        self.current_layer_fan_out = 1
        self.current_layer_scores = layer1_scores       # [K]
        self.current_layer_local_scores = layer1_scores  # layer-1: local == cumulative (no parent)
        self.current_tree_mask_for_topk_loop = None  # no tree mask until first EA forward

        self.cnet_step = 0
        torch.cuda.synchronize()
        self.time += time.time() - begin_time

    @torch.no_grad()
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.finished_overall_generation:
            self.current_episode_rewards = []

            _current_input_ids_tensor =  random.choice(self.input_ids_list)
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
            self.finished_overall_generation=False
        else:
            self._prepare_for_next_topk_cycle(self.accepted_hidden_state_base_for_next_topk, self.next_token_sampled_for_next_topk)

        return self._get_obs(), self._get_info()

    @torch.no_grad()
    def step(self, action):
        stop_token_id = self.model.tokenizer.convert_tokens_to_ids("<|eot_id|>") if self.model.tokenizer else -1

        self.base_reward = 0
        reward = 0
        terminated = False
        truncated = False
        info = {}

        # Action 0 = halt; otherwise k = number of parents to select (and fan-out per parent).
        k = H_MAP[int(action)]
        perform_depth_expansion_step = (k > 0) and (self.cnet_step < self.model.ea_layer.depth)

        if perform_depth_expansion_step:
            _t0 = time.time()

            n_curr = self.current_layer_scores.shape[0]
            sel_idx       = torch.topk(self.current_layer_scores, k, dim=-1).indices  # [k]
            parent_in_prev = sel_idx // self.current_layer_fan_out                     # [k]
            next_ea_hidden = self.current_ea_out_hidden[:, parent_in_prev]             # [1, k, H]

            draft_ids_sel = self.current_ea_topk_draft_ids.view(-1)[sel_idx]  # [k]
            if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
                next_ea_ids = draft_ids_sel[None]
            else:
                next_ea_ids = (draft_ids_sel + self.model.ea_layer.d2t[draft_ids_sel])[None]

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
            self.current_parent_entropies = -(last_p.exp() * last_p).sum(dim=-1)  # [k]
            top = torch.topk(last_p, k, dim=-1)
            topk_index, topk_p = top.indices, top.values           # [k, k] each

            parent_scores = self.current_layer_scores[sel_idx]  # [k]
            cu_scores     = topk_p + parent_scores[:, None]     # [k, k]

            if self.model.ea_layer.config.vocab_size == self.model.ea_layer.config.draft_vocab_size:
                self.ss_token_list.append(topk_index)
            else:
                self.ss_token_list.append(topk_index + self.model.ea_layer.d2t[topk_index])
            self.scores_list.append(cu_scores)

            # Each of the k selected parents (1-indexed absolute position) is parent to k children.
            sel_abs = self.total_candidates - n_curr + 1 + sel_idx  # [k] 1-indexed
            self.flat_parents_list.append(sel_abs.repeat_interleave(k))
            self.total_candidates += k * k

            self.current_layer_scores      = cu_scores.view(-1)   # [k²]
            self.current_layer_local_scores = topk_p.view(-1)     # [k²]
            self.current_ea_out_hidden      = out_hidden           # [1, k, H]
            self.current_ea_topk_draft_ids  = topk_index          # [k, k]
            self.current_layer_fan_out      = k
            self.cnet_step += 1

            torch.cuda.synchronize()
            self.time += time.time() - _t0
        else: 
            _t0 = time.time()

            _scores_cat_list = torch.cat([s.reshape(-1) for s in self.scores_list])
            _ss_token_cat_list = torch.cat([s.reshape(-1) for s in self.ss_token_list])

            _actual_total_tokens = min(_ss_token_cat_list.shape[0], self.model.ea_layer.total_tokens)

            top_scores_indices = torch.topk(_scores_cat_list, _actual_total_tokens, dim=-1).indices
            top_scores_indices_sorted = torch.sort(top_scores_indices).values

            _draft_tokens_flat = _ss_token_cat_list[top_scores_indices_sorted]
            self.finalized_draft_tokens = torch.cat((self.current_sample_token_for_topk.to(self.device), _draft_tokens_flat), dim=0).unsqueeze(0)

            # Parent recovery: flat_parents_list[i] has one entry per candidate in that layer
            # storing its 1-indexed absolute parent (0 = root).  Direct index, no chunk arithmetic.
            _flat_parents      = torch.cat(self.flat_parents_list, dim=0)
            _draft_parents_flat = _flat_parents[top_scores_indices_sorted].long()
            
            _mask_index = torch.searchsorted(top_scores_indices_sorted, _draft_parents_flat - 1, right=False)
            _mask_index[_draft_parents_flat == 0] = -1 
            _mask_index = _mask_index + 1
            _mask_index_list_local = _mask_index.tolist()

            _tree_mask_bool = torch.eye(_actual_total_tokens + 1).bool()  # CPU, matches cnets.py
            _tree_mask_bool[:, 0] = True
            for i in range(_actual_total_tokens):
                _tree_mask_bool[i + 1].add_(_tree_mask_bool[_mask_index_list_local[i]])

            self.finalized_tree_mask = _tree_mask_bool.float()[None, None]
            self.finalized_tree_position_ids = torch.sum(_tree_mask_bool, dim=1) - 1
            max_depth = torch.max(self.finalized_tree_position_ids) + 1
            noleaf_index = torch.unique(_mask_index).tolist()
            noleaf_num = len(noleaf_index) - 1
            leaf_num = _actual_total_tokens - noleaf_num

            retrieve_indices = torch.zeros(leaf_num, max_depth.item(), dtype=torch.long) - 1
            retrieve_indices = retrieve_indices.tolist()

            rid = 0
            position_ids_list = self.finalized_tree_position_ids.tolist()

            for i in range(_actual_total_tokens + 1):
                if i not in noleaf_index:
                    cid = i
                    depth = position_ids_list[i]
                    for j in reversed(range(depth + 1)):
                        retrieve_indices[rid][j] = cid
                        cid = _mask_index_list_local[cid - 1]
                    rid += 1

            if self.logits_processor is not None:
                maxitem = _actual_total_tokens + 5

                def custom_sort(lst):
                    sort_keys = []
                    for i in range(len(lst)):
                        sort_keys.append(lst[i] if lst[i] >= 0 else maxitem)
                    return sort_keys

                retrieve_indices = sorted(retrieve_indices, key=custom_sort)

            retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
            del _mask_index, _mask_index_list_local, noleaf_index, noleaf_num, leaf_num, max_depth, rid

            self.finalized_retrieve_indices = retrieve_indices
        
            # --- 2. Main Model Verification ---
            self.model.base_model.model.tree_mask = self.finalized_tree_mask.to(self.device)
            _final_drafts = self.finalized_draft_tokens.to(self.device)

            logits_verify, hidden_state_new_verify, _ = tree_decoding(
                self.model, _final_drafts, self.past_key_values,
                self.finalized_tree_position_ids.to(self.device),
                self.current_input_ids,
                self.finalized_retrieve_indices.to(self.device)
            )
            # --- 3. Evaluate Posterior ---
            padding_verify = (torch.zeros(1, 1, dtype=torch.long, device=self.device) - 1)
            draft_tokens_padded_verify = torch.cat((_final_drafts, padding_verify), dim=1)
            _candidates_verify = draft_tokens_padded_verify[0, self.finalized_retrieve_indices]

            best_candidate_idx, accept_length, sample_p = evaluate_posterior(
                logits_verify, _candidates_verify, self.logits_processor
            )
            self.accept_length = accept_length 

            torch.cuda.synchronize()
            self.time += time.time() - _t0

            # --- 4. Update Main State (current_input_ids, KV cache) ---
            prev_input_len = self.current_input_ids.shape[1]
            accepted_tokens_sequence = _candidates_verify[best_candidate_idx, :self.accept_length + 1]
            self.current_input_ids = torch.cat(
                (self.current_input_ids, accepted_tokens_sequence.unsqueeze(0).to(self.current_input_ids.device)), dim=-1
            )

            select_indices = (
                self.finalized_retrieve_indices[best_candidate_idx, : self.accept_length + 1] + prev_input_len
            )
            for past_key_values_data in  self.past_key_values_data:
                tgt = past_key_values_data[..., select_indices.to(past_key_values_data.device), :]
                dst = past_key_values_data[..., prev_input_len: prev_input_len + tgt.shape[-2], :]
                dst.copy_(tgt, non_blocking=True)
            self.current_length_data.fill_(self.current_input_ids.shape[1])
            self.new_token_count += accepted_tokens_sequence.shape[0]

            # --- 5. Prepare for the NEXT topK_generate Cycle ---
            retrieve_hidden_state_new = hidden_state_new_verify[:, self.finalized_retrieve_indices]
            accepted_hidden_state_base_for_next_topk = retrieve_hidden_state_new[:, best_candidate_idx, : self.accept_length + 1]
            next_token_sampled_for_next_topk = torch.argmax(sample_p)[None, None]
            self.accepted_hidden_state_base_for_next_topk = accepted_hidden_state_base_for_next_topk
            self.next_token_sampled_for_next_topk = next_token_sampled_for_next_topk
            reward = (self.accept_length + 1) / (self.time * 100)
            self.base_reward = reward
            self.current_episode_rewards.append(reward)
            terminated=True
            if stop_token_id != -1 and stop_token_id in self.current_input_ids[0, self.input_len:].tolist():
                self.finished_overall_generation = True
            if self.model.tokenizer and self.model.tokenizer.eos_token_id in self.current_input_ids[0, self.input_len:].tolist():
                self.finished_overall_generation = True
            if self.current_input_ids.shape[1] >= 1748 : 
                self.finished_overall_generation = True
            if self.new_token_count>=1024:
                self.finished_overall_generation = True
        
        info = self._get_info()
        info.update({
            'token_right': float(self.accept_length + 1) if hasattr(self, 'accept_length') and self.accept_length is not None else 0.0,
            't_draft': self.time,
            'base_reward': self.base_reward,
            'action': action,
            'current_seq_len': self.current_input_ids.shape[1] if self.current_input_ids is not None else 0,
            'reward_current_step': reward,
        })

        if terminated and self.current_episode_rewards:
            info['avg_episode_reward_per_step'] = self.current_episode_rewards

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass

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
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        depth=args.max_depth,
        top_k=args.beam_width,
        total_token=args.total_tokens,
        use_eagle3=True,
        use_dyn_len=False,
    ).to("cuda")
    model.eval()
    tokenizer = model.get_tokenizer()

    # Load dataset
    input_ids_list = []
    datasets=[]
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
                if args.use_reference:
                    messages.append({"role": "assistant", "content": data["reference"][0]})
                    prompt_start = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                    input_ids = tokenizer.encode(prompt_start, add_special_tokens=False, return_tensors="pt")
                    input_ids = input_ids[:, :1748]
                    if index == 0:
                        print(prompt_start)
                else:
                    prompt_start = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    input_ids = tokenizer.encode(prompt_start, add_special_tokens=False, return_tensors="pt")
                    if input_ids.shape[1] > 1748:
                        continue
                input_ids_list.append(input_ids)
    
    # Split into train / val (fixed seed for reproducibility)
    _rng = random.Random(42)
    _val_indices = set(_rng.sample(range(len(input_ids_list)), min(20, len(input_ids_list))))
    val_ids_list   = [ids for i, ids in enumerate(input_ids_list) if i in _val_indices]
    train_ids_list = [ids for i, ids in enumerate(input_ids_list) if i not in _val_indices]
    print(f"Dataset split: {len(train_ids_list)} train, {len(val_ids_list)} val prompts")

    # Initialize Environment
    logits_processor = None
    env     = SpeculativeDecodingEnv(model, logits_processor, train_ids_list)

    vec_env = DummyVecEnv([lambda: env])
    vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # RL Model Config
    policy_kwargs = dict(
        activation_fn = torch.nn.ReLU,
        net_arch = dict(pi=args.pi_arch if args.pi_arch != [-1] else [], vf=args.vf_arch)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy_device = device

    args.warmup_timesteps=0.01*args.total_timesteps
    learning_rate_schedule = adawm_schedule(
        args.lr,
        args.warmup_timesteps,
        args.total_timesteps
    )

    checkpoint_path = args.rl_checkpoint_path
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from: {checkpoint_path}")
        model_rl = PPO.load(
            checkpoint_path,
            env=vec_norm,
            device=policy_device,
            learning_rate=learning_rate_schedule,
            clip_range=args.clip_range,
            clip_range_vf=args.clip_range_vf,
            vf_coef=args.vf_coef,
            tensorboard_log=os.path.join(args.save_path,"ppo_speculative_tensorboard"),
            verbose=1,
        )
    else:
        model_rl = PPO(
            "MlpPolicy",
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
            tensorboard_log=os.path.join(args.save_path,"ppo_speculative_tensorboard"),
            device=policy_device,
            ent_coef=args.ent_coef,
            learning_rate=learning_rate_schedule,
        )
        # Bias action index 2 (k=10) so the policy prefers it at initialisation.
        # with torch.no_grad():
        #     model_rl.policy.action_net.bias[1] += 0.3

    custom_tensorboard_callback = CustomTensorboardCallback(save_freq=args.eval_freq, model=model, val_ids_list=val_ids_list, vec_norm=vec_norm)
    wandb_callback = WandbCallback(
        gradient_save_freq=0,
        verbose=2,
    )
    callback_list = CallbackList([custom_tensorboard_callback, wandb_callback])
    print("\nStarting RL training with single action (total_tokens)...")
    model_rl.learn(
        total_timesteps=args.total_timesteps, 
        progress_bar=True, 
        callback=callback_list
    )
    print("RL training finished.")
    run.finish()
    final_path = os.path.join(args.save_path, "ppo_speculative_decoder_controller_v1_single_action")
    model_rl.save(final_path)
    print("Model saved.")
    env.close()