import copy
import json
import time

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import os
from transformers import PreTrainedModel, PretrainedConfig, AutoConfig

from .modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from .modeling_mixtral_kv import MixtralForCausalLM as KVMixtralForCausalLM
from .modeling_qwen2_kv import LlamaForCausalLM as KVQwen2ForCausalLM
try:
    from .modeling_qwen3_kv import Qwen3ForCausalLM as KVQwen3ForCausalLM
    from .modeling_qwen3_moe_kv import Qwen3ForCausalLM as KVQwen3MoeForCausalLM
except ImportError:  # transformers >= 4.57 (no LossKwargs): Qwen3 KV models need the mg_ltd env
    KVQwen3ForCausalLM = KVQwen3MoeForCausalLM = None
from .utils import *
#from .utils_gammatune import *
#from .utils_c2t import *
#from .utils_disco import *
#from .utils_spec_plus import *
from .kv_cache import initialize_past_key_values

from .cnets import Model
from .cnets1 import Model as Model1
# from .cnets_c2t import Model as Modelc2t
from .configs import EConfig
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from gymnasium import spaces
class C2TModel(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.ffn(x).squeeze(-1)

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=12,  hidden_dim=128):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 不加 sigmoid
        )

    def forward(self, x):
        return self.ffn(x).squeeze(-1)

class DynamicLengthFFN(nn.Module):
    def __init__(self, input_dim, hidden_dims=[256,64], embedding_dim=128, max_draft_len=30):
        super(DynamicLengthFFN, self).__init__()
        
        self.draft_embedding = nn.Embedding(max_draft_len, embedding_dim)
        
        layers = []
        # Adjust the input dimension for the first linear layer
        prev_dim = input_dim + embedding_dim 
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.ffn = nn.Sequential(*layers)
    
    def forward(self, x, draft_len):
        # Ensure draft_len is LongTensor and clamp values to be valid indices [0, max_draft_len-1]
        # Assuming draft_len input is 0-based index corresponding to length 1 onwards
        # Or if draft_len represents actual length (1 to 30), subtract 1
        # Let's assume draft_len is 0-indexed for now. Clamp to [0, 29]
        clamped_draft_len = torch.clamp(draft_len.long(), 0, self.draft_embedding.num_embeddings - 1)
        # Lookup embeddings: shape [batch_size, embedding_dim] or [batch_size*seq_len, embedding_dim]
        # Need to handle potential singleton dimension if draft_len comes in as [N, 1]
        draft_embed = self.draft_embedding(clamped_draft_len.squeeze(-1)) 

        # Concatenate features and draft embeddings
        combined_input = torch.cat([x, draft_embed], dim=-1)
        
        return self.ffn(combined_input)
class TotalTokenPredictor(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, max_draft_len=24, embedding_dim=64):
        super(TotalTokenPredictor, self).__init__()
        self.draft_embedding = nn.Embedding(max_draft_len, embedding_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim+embedding_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, features,draft_len):

        draft_embedding = self.draft_embedding(draft_len)
        x = self.relu(self.fc1(features))
        x = self.dropout(x)
        x = self.relu(self.fc2(torch.cat([x, draft_embedding], dim=-1)))
        x = self.dropout(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x
class SiLUResidualNetD1(nn.Module):
    def __init__(self, input_dim=5120):
        super(SiLUResidualNetD1, self).__init__()
        self.res_block = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.SiLU()
        )
        self.proj = nn.Linear(input_dim, 1024)  # 残差投影层
        self.output_layer = nn.Linear(1024, 1)

    def forward(self, x):
        residual = self.proj(x)  # [batch, 1024]
        out = self.res_block(x)  # [batch, 1024]
        out = out + residual     # [batch, 1024]
        out = self.output_layer(out)
        return out.squeeze(-1)

def load_dynamic_length_model(model_path='/home/azureuser/jiebin/GCR1672_EAGLE/predict_models/hid4096_score64_emb128_layer2_train1w/checkpoint_epoch_3.pt'):
    input_dim = 4160
    
    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DynamicLengthFFN(input_dim).to("cuda")
    
    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # 将模型设置为评估模式
    model.eval()
    model.to(torch.float32)
    print(f"模型已成功从 {model_path} 加载")
    return model

def load_dynamic_token_model(model_path=""):
    input_dim = 2
    
    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TotalTokenPredictor(input_dim=input_dim).to("cuda")
    
    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # 将模型设置为评估模式
    model.eval()
    model.to(torch.float32)
    print(f"模型已成功从 {model_path} 加载")
    return model
def load_rl_model(model_path=""):
    model = PPO.load(model_path,device="cuda")
    policy=model.policy
    policy.to("cuda")
    policy.eval()
    try:
        # Check for PyTorch 2.0+
        if hasattr(torch, 'compile'):
            if hasattr(policy, 'mlp_extractor') and hasattr(policy.mlp_extractor, 'policy_net'):
                # Using mode="reduce-overhead" is great for small models and fast compilation
                policy.mlp_extractor.policy_net = torch.compile(policy.mlp_extractor.policy_net, mode="reduce-overhead")
                print("  - Successfully compiled 'policy_net'")

            if hasattr(policy, 'mlp_extractor') and hasattr(policy.mlp_extractor, 'value_net'):
                policy.mlp_extractor.value_net = torch.compile(policy.mlp_extractor.value_net, mode="reduce-overhead")
                print("  - Successfully compiled 'value_net'")

            if hasattr(policy, 'action_net'):
                policy.action_net = torch.compile(policy.action_net, mode="reduce-overhead")
                print("  - Successfully compiled 'action_net'")
        else:
            print("  - torch.compile not available (PyTorch < 2.0). Skipping.")
            # Fallback to JIT scripting if you want
            policy.mlp_extractor.policy_net = torch.jit.script(policy.mlp_extractor.policy_net)
    except Exception as e:
        print(f"Warning: Model compilation failed. Error: {e}")
    return policy
def load_rl_token_model(model_path=""):
    model = PPO.load(model_path,device="cuda")
    policy=model.policy
    policy_net=policy.mlp_extractor.policy_net
    action_net=policy.action_net
    class PolicyWrapper(nn.Module):

        def __init__(self, policy_net: nn.Module, action_net: nn.Module):


            super().__init__()
            # 直接将传入的模块作为子模块
            self.policy_net = policy_net
            self.action_net = action_net
            
        def forward(self, obs: torch.Tensor) -> torch.Tensor:

            latent_pi = self.policy_net(obs)
            logits = self.action_net(latent_pi)
            return logits
    combined_model = PolicyWrapper(policy_net, action_net).to("cuda")
    #combined_model.to(dtype=torch.float16)
    combined_model.eval()
    return combined_model

def load_rl_width_model(model_path=""):
    import pickle

    _WIDTH_OBS_DIM = 103

    model = PPO.load(model_path, device="cpu")
    policy = model.policy
    policy_net = policy.mlp_extractor.policy_net
    action_net = policy.action_net

    # Load VecNormalize running stats saved alongside the PPO checkpoint.
    base = model_path[:-4] if model_path.endswith(".zip") else model_path
    vecnorm_path = base + "_vecnorm.pkl"
    obs_rms_mean = obs_rms_var = None
    if os.path.exists(vecnorm_path):
        with open(vecnorm_path, "rb") as f:
            vecnorm = pickle.load(f)
        obs_rms_mean = torch.tensor(vecnorm.obs_rms.mean, dtype=torch.float32)
        obs_rms_var  = torch.tensor(vecnorm.obs_rms.var,  dtype=torch.float32)
        print(f"Loaded VecNormalize obs stats from {vecnorm_path}")
    else:
        print(f"Warning: no VecNormalize stats found at {vecnorm_path}; obs will not be normalized")

    _WIDTH_OBS_DIM_LOCAL = _WIDTH_OBS_DIM  # capture in closure

    class WidthWrapper(nn.Module):
        """GPU forward with CUDA graph replay."""
        def __init__(self):
            super().__init__()
            self.policy_net = policy_net
            self.action_net = action_net
            if obs_rms_mean is not None:
                self.register_buffer("obs_mean", obs_rms_mean)
                self.register_buffer("obs_var",  obs_rms_var)
            else:
                self.obs_mean = self.obs_var = None
            self._graph      = None
            self._static_obs = None
            self._static_out = None

        def _run(self, obs):
            # Raw cumulative scores, as in rl_width's training env (no division by depth).
            if self.obs_mean is not None:
                obs = torch.clamp(
                    (obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8),
                    -10.0, 10.0,
                )
            latent_pi = self.policy_net(obs)
            logits    = self.action_net(latent_pi)
            return logits.argmax(dim=-1)

        def capture(self, dev):
            """Compile _run for kernel fusion, then capture the fused kernels in a CUDA graph.
            forward() replays the graph directly, bypassing TorchDynamo guard checks entirely."""
            self._static_obs = torch.zeros(1, _WIDTH_OBS_DIM_LOCAL, dtype=torch.float32, device=dev)
            # Compile: Inductor fuses pointwise obs-scaling + normalisation into one kernel
            compiled_run = torch.compile(
                self._run,
                fullgraph=True,
                options={
                    "triton.cudagraphs": False,
                    "max_autotune": True,
                }
            )
            # Warmup: triggers Inductor compilation and initialises cuBLAS workspace
            for _ in range(3):
                compiled_run(self._static_obs)
            torch.cuda.synchronize(dev)
            # Capture the fused kernel sequence — replay skips all Python/Dynamo overhead
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_out = compiled_run(self._static_obs)

        def forward(self, obs):
            """obs: [1, _WIDTH_OBS_DIM] float32 on same GPU device."""
            self._static_obs.copy_(obs)
            self._graph.replay()
            return (0, 10, 50)[int(self._static_out)]

    import copy

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # CPU instance (independent deepcopy of weights so GPU .to() can't corrupt it)
    cpu_ffn = copy.deepcopy(WidthWrapper()).to(torch.float32).to("cpu").eval()

    # GPU instance (another independent deepcopy)
    gpu_ffn =  copy.deepcopy(WidthWrapper()).to(torch.float32).to(dev).eval()
    with torch.no_grad():
        gpu_ffn.capture(dev)

    # Sanity check: compare CPU and GPU outputs on random inputs
    print("Checking CPU vs GPU WidthWrapper agreement...")
    torch.manual_seed(42)
    with torch.no_grad():
        for i in range(10):
            _obs_cpu = torch.randn(1, _WIDTH_OBS_DIM, dtype=torch.float32)
            _obs_gpu = _obs_cpu.to(dev)
            _act_cpu = int(cpu_ffn._run(_obs_cpu).item())
            _act_gpu = int(gpu_ffn(_obs_gpu).item())
            match = "OK" if _act_cpu == _act_gpu else "MISMATCH"
            print(f"  [{i}] cpu={_act_cpu} gpu={_act_gpu} {match}")
            assert _act_cpu == _act_gpu, (
                f"CPU/GPU action mismatch on sample {i}: cpu={_act_cpu} gpu={_act_gpu}"
            )
    print("CPU vs GPU check passed.")

    return gpu_ffn


def load_rl_joint_model(model_path="", width_map=None, size_map=None):
    """Load a joint width + size policy trained by rl/rl_joint.py.

    Reads the actor weights straight from the checkpoint's policy.pth (no need to import
    rl_joint's policy class) plus the *_vecnorm.pkl stats, and returns
    (width_ffn, size_ffn) CUDA-graph wrappers for cnets.topK_genrate:
      width_ffn(obs [1, 103])  -> k from H_MAP; topK_genrate uses launch()/result() to
                                  decide one layer ahead
      size_ffn(obs [1, 210])   -> total_tokens from SIZE_MAP
    """
    import pickle
    import zipfile
    import io

    H_MAP    = tuple(width_map or list(range(0, 101, 10)))  # the --width_map / --size_map the policy was trained with
    SIZE_MAP = tuple(size_map or [25, 50, 60, 75, 100, 125, 150, 175, 200])

    with zipfile.ZipFile(model_path) as zf:
        state = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu")

    def _build_mlp(prefix, head_prefix):
        idx = sorted({int(k[len(prefix):].split(".")[0]) for k in state if k.startswith(prefix)})
        layers = []
        for i in idx:
            w = state[f"{prefix}{i}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w, "bias": state[f"{prefix}{i}.bias"]})
            layers += [lin, nn.ReLU()]
        hw = state[f"{head_prefix}.weight"]
        head = nn.Linear(hw.shape[1], hw.shape[0])
        head.load_state_dict({"weight": hw, "bias": state[f"{head_prefix}.bias"]})
        in_dim = state[f"{prefix}{idx[0]}.weight"].shape[1] if idx else hw.shape[1]
        return nn.Sequential(*layers), head, in_dim

    width_net, width_head, width_dim = _build_mlp("width_net.", "width_action_head")
    size_net,  size_head,  size_dim  = _build_mlp("size_net.",  "size_action_head")
    if width_head.out_features != len(H_MAP):  # otherwise action indices silently map to the wrong widths
        raise ValueError(f"{model_path} has {width_head.out_features} width actions but H_MAP has "
                         f"{len(H_MAP)} {H_MAP}; it was trained with a different H_MAP")
    if size_head.out_features != len(SIZE_MAP):  # otherwise action indices silently map to the wrong sizes
        raise ValueError(f"{model_path} has {size_head.out_features} size actions but SIZE_MAP has "
                         f"{len(SIZE_MAP)} {SIZE_MAP}; it was trained with a different SIZE_MAP")

    # VecNormalize stats cover the full obs [mode | width_obs | size_obs].
    base = model_path[:-4] if model_path.endswith(".zip") else model_path
    vecnorm_path = base + "_vecnorm.pkl"
    obs_mean = obs_var = None
    if os.path.exists(vecnorm_path):
        with open(vecnorm_path, "rb") as f:
            vecnorm = pickle.load(f)
        obs_mean = torch.tensor(vecnorm.obs_rms.mean, dtype=torch.float32)
        obs_var  = torch.tensor(vecnorm.obs_rms.var,  dtype=torch.float32)
        print(f"Loaded VecNormalize obs stats from {vecnorm_path}")
    else:
        print(f"Warning: no VecNormalize stats found at {vecnorm_path}; obs will not be normalized")

    class _GraphedActor(nn.Module):
        """Same as rl_joint._GraphedActor: normalise -> MLP -> argmax, replayed via a CUDA graph."""
        def __init__(self, net, head, obs_slice, action_map=None):
            super().__init__()
            self.net, self.head = net, head
            self.obs_dim = obs_slice.stop - obs_slice.start
            self.action_map = action_map
            if obs_mean is not None:
                self.register_buffer("obs_mean", obs_mean[obs_slice].clone())
                self.register_buffer("obs_var",  obs_var[obs_slice].clone())
            else:
                self.obs_mean = self.obs_var = None
            self._graph = self._static_obs = self._static_out = None

        def _run(self, obs):
            if self.obs_mean is not None:
                obs = torch.clamp((obs.float() - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)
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

        def forward(self, obs):
            self._static_obs.copy_(obs)
            self._graph.replay()
            return self.action_map[int(self._static_out.item())]

        def launch(self, obs):
            """Queue the policy asynchronously (on a dedicated high-priority CUDA stream so it
            overlaps on the GPU with the current draft layer's EA forward); read later via result()."""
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

        def result(self):
            """Wait only for the policy stream event recorded at launch(), then return the action."""
            self._done.synchronize()
            return self.action_map[int(self._host_out[0])]

        def _capture_scores(self, n):
            # Graph for a layer of n nodes: top-N cumulative/local scores + scalars (+ 6 prob/DDD
            # summaries when obs_dim == 109) -> normalise -> MLP -> argmax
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

        def capture_size_obs(self, dev, size_map, top_n=200):
            """Capture fused size-obs construction (masked top-N + cumsum exp) -> norm -> MLP -> argmax."""
            self.top_n = int(top_n)
            self._size_top_buf = torch.zeros(self.top_n, dtype=torch.float32, device=dev)
            self._size_scalars_pin = torch.zeros(3, dtype=torch.float32).pin_memory()
            self._size_scalars_np  = self._size_scalars_pin.numpy()
            self._size_scalars     = torch.zeros(3, dtype=torch.float32, device=dev)
            self._size_smap_idx  = torch.tensor([min(T - 1, self.top_n - 1) for T in size_map], dtype=torch.long, device=dev)
            self._size_arange200 = torch.arange(self.top_n, dtype=torch.float32, device=dev)
            self._size_zero200   = torch.zeros(self.top_n, dtype=torch.float32, device=dev)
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

        def run_top200(self, top_vals, n, cnet_step, initial_len_posi):
            """Run fused size obs + policy graph from pre-computed top-n scores (avoids eager obs & dup topk)."""
            if n == self.top_n:
                self._size_top_buf.copy_(top_vals)
            else:
                self._size_top_buf[:n].copy_(top_vals)
            self._size_scalars_np[:] = (cnet_step, initial_len_posi, n)
            self._size_scalars.copy_(self._size_scalars_pin, non_blocking=True)
            self._size_graph.replay()
            return self.action_map[int(self._size_out.item())]

    dev = torch.device("cuda")
    width_ffn = _GraphedActor(width_net, width_head, slice(1, 1 + width_dim),
                              action_map=H_MAP).to(dev).eval()
    size_ffn  = _GraphedActor(size_net, size_head, slice(1 + width_dim, 1 + width_dim + size_dim),
                              action_map=SIZE_MAP).to(dev).eval()
    size_top_n = size_dim - 2 - len(SIZE_MAP)
    size_ffn.top_n = size_top_n
    with torch.no_grad():
        width_ffn.capture(dev)
        # layer sizes after a width-k expansion, plus the first layer's (top_k nodes)
        width_ffn.capture_scores(dev, sorted({10, 20, 24} | {k * k for k in H_MAP if k} | {k for k in H_MAP if k}))
        size_ffn.capture(dev)
        size_ffn.capture_size_obs(dev, SIZE_MAP, top_n=size_top_n)
    print(f"Loaded joint policy from {model_path} (width obs {width_dim}, size obs {size_dim}, "
          f"{width_head.out_features} width / {size_head.out_features} size actions)")
    return width_ffn, size_ffn


def enable_eager_policy(model) -> None:
    """Replace CUDA-graphed/pipelined joint actors with eager synchronous wrappers that execute
    the exact same math and produce identical trees without CUDA graph or pipeline overlap."""
    real_w, real_s = model.dyn_width_ffn, getattr(model, "dyn_size_ffn", None)
    if real_w is not None:
        obs_dim = real_w.obs_dim
        rich = (obs_dim == 109)
        N = 50 if rich else (obs_dim - 3) // 2

        class _EagerWidth(nn.Module):
            def __init__(self):
                super().__init__()
                self._k = 10
            def launch(self, obs):
                self._k = real_w.action_map[int(real_w._run(obs).item())]
            def launch_scores(self, scores, local, scalars):
                dev = scores.device
                s = scores.reshape(-1).float()
                l = local.reshape(-1).float()
                m = min(N, s.numel())
                obs = torch.zeros(1, obs_dim, dtype=torch.float32, device=dev)
                top_s = torch.topk(s, m).values
                top_l = torch.topk(l, m).values
                obs[0, :m] = top_s
                obs[0, N:N + m] = top_l
                obs[0, 2 * N] = float(scalars[0])
                obs[0, 2 * N + 1] = float(scalars[1])
                obs[0, 2 * N + 2] = float(scalars[2])
                if rich:
                    k10 = min(10, m)
                    p_s = top_s.exp()
                    obs[0, 2 * N + 3] = p_s[0]
                    obs[0, 2 * N + 4] = p_s[:k10].sum()
                    obs[0, 2 * N + 5] = p_s.sum()
                    obs[0, 2 * N + 6] = torch.logsumexp(top_s[:k10], 0)
                    obs[0, 2 * N + 7] = top_s[0] - top_s[k10 - 1]
                    obs[0, 2 * N + 8] = top_l[:k10].exp().mean()
                self._k = real_w.action_map[int(real_w._run(obs).item())]
            def result(self):
                return self._k

        model.dyn_width_ffn = _EagerWidth()

    if real_s is not None:
        class _EagerSize(nn.Module):
            top_n = getattr(real_s, "top_n", 200)
            def forward(self, obs):
                return real_s.action_map[int(real_s._run(obs).item())]

        model.dyn_size_ffn = _EagerSize()

    model.fast_sys = False
    model.ea_layer.fast_tree_finalization = False
    model.ea_layer.use_draft_graph = False

def load_rl_depth_model(model_path=""):
    model = PPO.load(model_path,device="cpu")
    policy=model.policy
    policy_net=policy.mlp_extractor.policy_net
    action_net=policy.action_net
    class PolicyWrapper(nn.Module):

        def __init__(self, policy_net: nn.Module, action_net: nn.Module):


            super().__init__()
            # 直接将传入的模块作为子模块
            self.policy_net = policy_net
            self.action_net = action_net
            
        def forward(self, obs: torch.Tensor) -> torch.Tensor:

            latent_pi = self.policy_net(obs)
            logits = self.action_net(latent_pi)
            return logits
    combined_model = PolicyWrapper(policy_net, action_net).to("cuda")
    #combined_model.to(dtype=torch.float16)
    combined_model.eval()
    return combined_model
#     model = PPO.load(model_path,device="cpu")
#     policy=model.policy
#     policy.to("cpu")
#     policy.eval()

#     return policy
class EaModel(nn.Module):

    def __init__(
            self,
            use_eagle3,
            base_model,
            base_model_name_or_path,
            ea_model_path,
            total_token,
            depth,
            top_k,
            threshold,
            ea_layer_state_dict,
            use_dyn_len=False,
            use_dyn_token=False,
            token_model="",
            depth_model="",
            use_rl=False,
            dyn_depth_type="",
            use_dyn_width=False,
            width_model="",
            use_dyn_joint=False,
            joint_model="",
            width_map=None,
            size_map=None,
    ):

        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = base_model.lm_head.weight.shape[-1]
        self.vocab_size = base_model.lm_head.weight.shape[0]
        self.base_model_name_or_path = base_model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name_or_path, use_fast=False)
        self.use_eagle3 = use_eagle3
        self.accept_length=[]
        self.dyn_tokens=[]
        self.cnet_steps=[]
        self.dtimes=[]
        self.layer_ks=[]
        config = EConfig.from_pretrained(ea_model_path)
        with open(ea_model_path, "r") as f:
            con = json.loads(f.read())
        try:
            bias = con["bias"]
        except:
            bias = True
        _arch = (con.get("architectures") or [""])[0]
        standalone = (_arch.endswith("ForCausalLM") and "Eagle" not in _arch and con.get("num_hidden_layers", 1) > 1
                      and "fc.weight" not in ea_layer_state_dict)  # small LM drafter (e.g. Qwen3-0.6B); some EAGLE heads (yuhuili/EAGLE3-Vicuna1.3-13B) ship the target's config
        if standalone:
            from .standalone_draft import StandaloneDraftModel
            self.ea_layer = StandaloneDraftModel(os.path.dirname(ea_model_path), total_tokens=total_token, depth=depth,
                                                 top_k=top_k, threshold=threshold)
        elif use_eagle3:
            self.ea_layer = Model(config, bias=bias, total_tokens=total_token, depth=depth, top_k=top_k,
                              threshold=threshold, path=base_model_name_or_path,load_emb=True)
        else:
            self.ea_layer = Model1(config, bias=bias, total_tokens=total_token, depth=depth, top_k=top_k,
                                  threshold=threshold, path=base_model_name_or_path,load_emb=True)

        low_memory = False
        if use_dyn_len:
            self.dyn_depth_ffn = load_rl_depth_model(model_path=depth_model)
        else:
            self.dyn_depth_ffn = None
        if use_dyn_token:
            self.dyn_token_ffn=load_rl_token_model(model_path=token_model)
        else:
            self.dyn_token_ffn=None
        if use_rl:
            self.policy_net=load_rl_model()
        else:
            self.policy_net=None
        if use_dyn_joint:
            self.dyn_width_ffn, self.dyn_size_ffn = load_rl_joint_model(model_path=joint_model, width_map=width_map, size_map=size_map)
            self.ea_layer.size_map = tuple(size_map or [25, 50, 60, 75, 100, 125, 150, 175, 200])  # size-policy obs budgets (cnets.topK_genrate)
        elif use_dyn_width:
            self.dyn_width_ffn = load_rl_width_model(model_path=width_model)
            self.dyn_size_ffn = None
        else:
            self.dyn_width_ffn = None
            self.dyn_size_ffn = None
        device = base_model.model.layers[-1].self_attn.q_proj.weight.device
        if device != base_model.lm_head.weight.device:
            self.ea_layer.diff_device = True
            if not low_memory:
                self.ea_layer.headweight = base_model.lm_head.weight.clone().to(device)
            else:
                self.ea_layer.layer_device = device

        else:
            self.ea_layer.diff_device = False
        if self.use_eagle3 and not standalone and config.vocab_size==config.draft_vocab_size:
            del self.ea_layer.d2t,self.ea_layer.t2d
        if not standalone:  # the standalone drafter loads its own weights
            load_=self.ea_layer.load_state_dict(ea_layer_state_dict, strict=False)
        self.ea_layer.to(self.base_model.dtype).to(device)
        self.ea_layer.init_tree()
        self.fast_sys = bool(use_dyn_joint)
        if use_dyn_joint:
            self.ea_layer.fast_tree_finalization = True
            if hasattr(self.ea_layer, "enable_draft_graph"):
                self.ea_layer.enable_draft_graph(width_map or list(range(0, 101, 10)))

    def get_tokenizer(self):
        """Get the tokenizer of the base model.

        Returns:
            Tokenizer: The tokenizer of the base model.
        """
        return self.tokenizer

    @classmethod
    def from_pretrained(
            cls,
            use_eagle3=True,
            base_model_path=None,
            ea_model_path=None,
            total_token=60,
            depth=7,
            top_k=10,
            threshold=1.0,
            use_dyn_len=False,
            use_dyn_token=False,
            token_model="",
            depth_model="",
            use_rl=False,
            dyn_depth_type="",
            use_dyn_width=False,
            width_model="",
            use_dyn_joint=False,
            joint_model="",
            width_map=None,
            size_map=None,
            **kwargs,
    ):
        # assert Type=="LLaMA" or "Mixtral"
        Type = AutoConfig.from_pretrained(base_model_path).architectures[0]

        if Type == 'LlamaForCausalLM':
            base_model = KVLlamaForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )
        elif Type == 'Qwen2ForCausalLM':
            base_model = KVQwen2ForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )
        elif Type == "Qwen3ForCausalLM":
            base_model = KVQwen3ForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )
        elif Type == "Qwen3MoeForCausalLM":  # e.g. Qwen3-30B-A3B
            base_model = KVQwen3MoeForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )
        elif Type == "GptOssForCausalLM":  # e.g. openai/gpt-oss-20b (MXFP4); needs transformers >= 4.55 (env mg_gptoss)
            from .modeling_gpt_oss_kv import GptOssForCausalLM as KVGptOssForCausalLM
            base_model = KVGptOssForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )
        else:
            base_model = KVLlamaForCausalLM.from_pretrained(
                base_model_path, **kwargs
            )

        configpath = os.path.join(ea_model_path, "config.json")
        if not os.path.exists(configpath):
            configpath = hf_hub_download(ea_model_path, "config.json")

        with open(configpath) as f:
            _con = json.load(f)
        _arch = (_con.get("architectures") or [""])[0]
        _looks_standalone = _arch.endswith("ForCausalLM") and "Eagle" not in _arch and _con.get("num_hidden_layers", 1) > 1
        if _looks_standalone:
            # Some EAGLE heads (e.g. yuhuili/EAGLE3-Vicuna1.3-13B) ship the target's config; they are told apart from a
            # real small-LM drafter by an EAGLE pytorch_model.bin containing fc.weight.
            try:
                _p = os.path.join(ea_model_path, "pytorch_model.bin")
                if not os.path.exists(_p):
                    _p = hf_hub_download(ea_model_path, "pytorch_model.bin")
                _sd = torch.load(_p, map_location=base_model.device)
                ea_layer_state_dict = _sd if "fc.weight" in _sd else {}
            except Exception:
                ea_layer_state_dict = {}  # standalone LM drafter: StandaloneDraftModel loads its own (possibly sharded) weights
        else:
          try:
            load_model_path = os.path.join(ea_model_path, "pytorch_model.bin")
            if not os.path.exists(load_model_path):
                load_model_path = hf_hub_download(ea_model_path, "pytorch_model.bin")
            ea_layer_state_dict = torch.load(load_model_path,
                                             map_location=base_model.device)
          except:
            from safetensors.torch import load_file
            load_model_path = os.path.join(ea_model_path, "model.safetensors")
            if not os.path.exists(load_model_path):
                load_model_path = hf_hub_download(ea_model_path, "model.safetensors")
            ea_layer_state_dict = load_file(load_model_path)
        model = cls(
            use_eagle3,
            base_model,
            base_model_path,
            configpath,
            total_token,
            depth,
            top_k,
            threshold,
            ea_layer_state_dict,
            use_dyn_len=use_dyn_len,
            use_dyn_token=use_dyn_token,
            token_model=token_model,
            depth_model=depth_model,
            use_rl=use_rl,
            dyn_depth_type=dyn_depth_type,
            use_dyn_width=use_dyn_width,
            width_model=width_model,
            use_dyn_joint=use_dyn_joint,
            joint_model=joint_model,
            width_map=width_map,
            size_map=size_map,
        )

        if total_token == -1:
            device = model.base_model.model.layers[0].self_attn.q_proj.weight.device
            cans = [40, 48, 50, 56, 60]
            x = [1, 1.05, 1.07, 1.1, 1.13]
            times = []

            for i in range(len(cans)):
                length = cans[i]
                input_ids = torch.randint(0, model.config.vocab_size - 200, (1, length)).to(device)
                torch.cuda.synchronize()
                start_time = time.time()
                for _ in range(20):
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        outputs = model.base_model(input_ids)
                    torch.cuda.synchronize()
                torch.cuda.synchronize()
                end_time = time.time()
                times.append((end_time - start_time) / x[i])
            total_token = cans[times.index(min(times))]
            model.ea_layer.total_tokens = total_token - 1

        return model

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            past_key_values=None,
            output_orig=False,
            position_ids=None,
    ):

        with torch.inference_mode():
            # Pass input through the base model
            outputs = self.base_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            if output_orig:
                orig = self.base_model.lm_head(outputs[0])
            hidden_states = outputs[0]

        if output_orig:
            return outputs, orig, hidden_states
        else:
            return outputs, hidden_states

    @torch.no_grad()
    def eagenerate(
            self,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=2048,
            log=False,
            is_llama3=False,
            pre_len=False,
    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self.accept_length=[]
        self.cnet_steps=[]
        self.dyn_tokens=[]
        self.dtimes=[]
        self.layer_ks=[]
        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, hidden_state, sample_token = initialize_tree(
            input_ids, self, past_key_values, logits_processor
        )
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        pre_len_time_total=0
        pre_num_total=0
        for idx in range(max_length):
            #torch.compiler.cudagraph_mark_step_begin()
            # with Timer("all"):
            self.base_model.model.tree_mask = tree_mask

            draft_tokens = draft_tokens.to(input_ids.device)
            # with Timer("tree_decoding"):
            _fast_verify = getattr(self, "fast_sys", False)
            logits, hidden_state_new, outputs = tree_decoding(
                self,
                draft_tokens,
                past_key_values,
                tree_position_ids,
                input_ids,
                retrieve_indices,
                greedy=_fast_verify,
            )
            # retrieve_indices=tree_buffers["retrieve_indices"]
            # logits = logits[0, retrieve_indices]
            draft_tokens = torch.cat((draft_tokens, padding), dim=1)
            candidates = draft_tokens[0, retrieve_indices]
            best_candidate, accept_length, sample_p = evaluate_posterior(
                logits, candidates, logits_processor,
                retrieve_indices=(retrieve_indices if _fast_verify else None),
            )
            # print(accept_length)
            # with Timer("update_inference_inputs"):
            input_ids, draft_tokens, retrieve_indices, tree_mask, tree_position_ids, new_token, hidden_state, sample_token,pre_len_time,pre_num,cnet_step,dyn_token,accept_len,dtime,layer_ks = update_inference_inputs(
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                retrieve_indices,
                logits_processor,
                new_token,
                past_key_values_data,
                current_length_data,
                self,
                hidden_state_new,
                sample_p
            )
            self.accept_length.append(int(accept_len))
            self.dyn_tokens.append(int(dyn_token))
            self.cnet_steps.append(int(cnet_step))
            self.dtimes.append(dtime)
            self.layer_ks.append(layer_ks)
            pre_len_time_total+=pre_len_time
            pre_num_total+=pre_num
            if is_llama3:
                if stop_token_id in input_ids[0, input_len:].tolist():
                    break

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        if not log:
            return input_ids
        else:
            if pre_len:
                return input_ids, new_token, idx,pre_len_time_total,self.accept_length
            else:
                return input_ids, new_token, idx

    @torch.no_grad()
    def naivegenerate(
            self,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=2048,
            log=False,
            is_llama3=False,

    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")


        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        outputs = self.base_model(input_ids, past_key_values=past_key_values, use_cache=True)
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        for idx in range(max_length):
            if logits_processor is not None:
                logits = outputs.logits[:, -1]
                logits = logits_processor(None, logits)
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                input_id = torch.multinomial(probabilities, 1)
            else:
                input_id = outputs.logits[:, -1:].argmax(dim=-1)
            outputs = self.base_model(input_id, use_cache=True, past_key_values=past_key_values)
            input_ids = torch.cat([input_ids, input_id], dim=-1)
            new_token += 1

            if is_llama3:
                if stop_token_id in input_ids[0, input_len:].tolist():
                    break

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
        if not log:
            return input_ids
        else:
            return input_ids, new_token, idx

    @torch.no_grad()
    def ea_generate(
            self,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=2048,
            log=False,
            is_llama3=False,

    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")


        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, hidden_state, sample_token = initialize_tree(
            input_ids, self, past_key_values, logits_processor
        )
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        for idx in range(max_length):
            # with Timer("all"):
            self.base_model.model.tree_mask = tree_mask

            draft_tokens = draft_tokens.to(input_ids.device)
            # with Timer("tree_decoding"):
            _fast_verify = getattr(self, "fast_sys", False)
            logits, hidden_state_new, outputs = tree_decoding(
                self,
                draft_tokens,
                past_key_values,
                tree_position_ids,
                input_ids,
                retrieve_indices,
                greedy=_fast_verify,
            )
            # retrieve_indices=tree_buffers["retrieve_indices"]
            # logits = logits[0, retrieve_indices]
            draft_tokens = torch.cat((draft_tokens, padding), dim=1)
            candidates = draft_tokens[0, retrieve_indices]
            best_candidate, accept_length, sample_p = evaluate_posterior(
                logits, candidates, logits_processor,
                retrieve_indices=(retrieve_indices if _fast_verify else None),
            )
            # print(accept_length)
            # with Timer("update_inference_inputs"):
            input_ids, draft_tokens, retrieve_indices, tree_mask, tree_position_ids, new_token, hidden_state, sample_token, *_ = update_inference_inputs(
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                retrieve_indices,
                logits_processor,
                new_token,
                past_key_values_data,
                current_length_data,
                self,
                hidden_state_new,
                sample_p
            )

            yield input_ids

            if is_llama3:
                if stop_token_id in input_ids[0, input_len:].tolist():
                    break

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break

    @torch.no_grad()
    def naive_generate(
            self,
            input_ids,
            temperature=0.0,
            top_p=0.0,
            top_k=0.0,
            max_new_tokens=512,
            max_length=2048,
            log=False,
            is_llama3=False,

    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")


        if temperature > 1e-5:
            logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            logits_processor = None
        # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # Avoid modifying the input_ids in-place

        padding = (torch.zeros(1, 1, dtype=torch.long) - 1).to(input_ids.device)
        input_ids = input_ids.clone()
        self.ea_layer.reset_kv()

        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.base_model,max_length=max_length)
            self.past_key_values = past_key_values
            self.past_key_values_data = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        reset_tree_mode(self)
        outputs = self.base_model(input_ids, past_key_values=past_key_values, use_cache=True)
        new_token = 0
        max_length = max_length - self.ea_layer.total_tokens - 10
        for idx in range(max_length):
            if logits_processor is not None:
                logits = outputs.logits[:, -1]
                logits = logits_processor(None, logits)
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                input_id = torch.multinomial(probabilities, 1)
            else:
                input_id = outputs.logits[:, -1:].argmax(dim=-1)

            outputs = self.base_model(input_id, use_cache=True, past_key_values=past_key_values)
            input_ids = torch.cat([input_ids, input_id], dim=-1)
            new_token += 1

            yield input_ids

            if is_llama3:
                if stop_token_id in input_ids[0, input_len:].tolist():
                    break

            if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
                break
            if new_token > max_new_tokens:
                break
            if input_ids.shape[1] > max_length:
                break
