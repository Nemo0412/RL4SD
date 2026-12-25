# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" PyTorch LLaMA model."""
import copy
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "5"
import math
import numpy as np
from typing import List, Optional, Tuple, Union
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN

try:
    from .configs import EConfig
    from .utils_c import *
    from .choices import *
except:
    from configs import EConfig
    from utils_c import *
    from choices import *
    from utils import prepare_logits_processor



# Copied from transformers.models.bart.modeling_bart._make_causal_mask
def _make_causal_mask(
        input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
):
    """
    Make causal mask used for bi-directional self-attention.
    """
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


# Copied from transformers.models.bart.modeling_bart._expand_mask
def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    """
    Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`.
    """
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)

    inverted_mask = 1.0 - expanded_mask

    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaRotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


class LlamaLinearScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        t = t / self.scaling_factor

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)


class LlamaDynamicNTKScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                    (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", None) or self.hidden_size // self.num_heads  # explicit head_dim (e.g. Qwen3-30B-A3B draft: 32 x 128 > 2048)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings

        if getattr(config, "head_dim", None) is None and (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size * 2, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()

    def _init_rope(self):
        if self.config.rope_scaling is None:
            if hasattr(self.config, "rope_theta"):
                self.rotary_emb = LlamaRotaryEmbedding(self.head_dim,
                                                       max_position_embeddings=self.max_position_embeddings,
                                                       base=self.config.rope_theta)
            else:
                self.rotary_emb = LlamaRotaryEmbedding(self.head_dim,
                                                       max_position_embeddings=self.max_position_embeddings)
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                    self.head_dim, max_position_embeddings=self.max_position_embeddings, scaling_factor=scaling_factor
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                    self.head_dim, max_position_embeddings=self.max_position_embeddings, scaling_factor=scaling_factor
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.config.pretraining_tp > 1:
            slice = self.intermediate_size // self.config.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1
            )
            up_proj = torch.cat([F.linear(x, up_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.config.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LlamaDecoderLayeremb(nn.Module):
    def __init__(self, config, last=True):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config)
        self.mlp = LlamaMLP(config)
        self.last = last
        # self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_before_residual = getattr(config, "norm_before_residual", False)  # speculators/vLLM EAGLE-3 variant (e.g. RedHat drafters)
        # if self.index!=0:

        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
            self,
            input_emb: torch.Tensor,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """

        if self.norm_before_residual:
            hidden_states = self.hidden_norm(hidden_states)
            residual = hidden_states
        else:
            residual = hidden_states
            hidden_states = self.hidden_norm(hidden_states)
        input_emb = self.input_layernorm(input_emb)

        hidden_states = torch.cat((input_emb, hidden_states), dim=-1)


        # cache_hidden.append(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


@torch.no_grad()
def padding(tensor, left=True):
    zeropadding = torch.zeros_like(tensor[:, -1:])
    if left:
        tensor = torch.cat((zeropadding, tensor[:, :-1]), dim=1)
    else:
        tensor = torch.cat((tensor[:, 1:], zeropadding), dim=1)
    return tensor



def len_list(x, n):
    return [i for i in x if len(i) <= n]


class Model(nn.Module):
    def __init__(self, config, load_emb=False, path=None, bias=True, total_tokens=63, depth=5, top_k=8, threshold=1.0):
        super().__init__()
        self.config=config
        self.gradient_checkpointing = True
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.lm_head=nn.Linear(config.hidden_size,config.draft_vocab_size,bias=False)
        if load_emb and not hasattr(config, "target_hidden_size"):
            from safetensors import safe_open
            import json
            if not os.path.isdir(path):  # Hub id -> local snapshot
                from huggingface_hub import snapshot_download
                try:  # cached copy first (works offline / for gated repos already downloaded)
                    path = snapshot_download(path, allow_patterns=["*.json", "*.safetensors", "*.bin"], local_files_only=True)
                except Exception:
                    path = snapshot_download(path, allow_patterns=["*.json", "*.safetensors", "*.bin"])
            try:
                with open(os.path.join(path, "model.safetensors.index.json"), "r") as f:
                    index_json = json.loads(f.read())
                    emb_path = index_json["weight_map"]["model.embed_tokens.weight"]
                with safe_open(os.path.join(path, emb_path),
                               framework="pt",
                               device="cpu") as f:
                    tensor_slice = f.get_slice("model.embed_tokens.weight")
                    vocab_size, hidden_dim = tensor_slice.get_shape()
                    tensor = tensor_slice[:, :hidden_dim].float()
            except:
                with open(os.path.join(path, "pytorch_model.bin.index.json"), "r") as f:
                    index_json = json.loads(f.read())
                    emb_path = index_json["weight_map"]["model.embed_tokens.weight"]
                weights = torch.load(os.path.join(path, emb_path))
                tensor = weights["model.embed_tokens.weight"].float()
            self.embed_tokens.weight.data = tensor
        self.top_k = top_k
        self.total_tokens = total_tokens - 1
        self.depth = depth
        self.threshold = math.log(threshold)
        # print("total_tokens",total_tokens)
        # print("depth",depth)
        # print("top_k",top_k)
        # print("threshold",threshold)
        self.hidden_size = config.hidden_size
        self.midlayer = LlamaDecoderLayeremb(config)
        if hasattr(config, "target_hidden_size"):
            self.fc = nn.Linear(config.target_hidden_size * 3, self.hidden_size, bias=False)
        else:
            self.fc = nn.Linear(config.hidden_size * 3, self.hidden_size, bias=False)
        # speculators/vLLM EAGLE-3 variant (e.g. RedHat gpt-oss drafter): RMSNorm over the 3 concatenated target hidden states before fc
        self.input_norm = LlamaRMSNorm(self.fc.in_features, eps=config.rms_norm_eps) if getattr(config, "norm_before_fc", False) else None
        self.norm=LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.logsoftmax = nn.LogSoftmax(dim=-1)

        d2t=torch.zeros((config.draft_vocab_size),dtype=torch.long)
        t2d=torch.zeros((config.vocab_size),dtype=torch.bool)
        self.register_buffer("d2t", d2t)
        self.register_buffer("t2d", t2d)

        for param in self.embed_tokens.parameters():
            param.requires_grad = False
    def init_tree(self):
        self.tree_mask_init = torch.eye(self.top_k, device=self.embed_tokens.weight.device)[None, None]
        self.position_ids = torch.zeros(self.top_k, device=self.embed_tokens.weight.device, dtype=torch.long)
        self.tree_mask_init = self.tree_mask_init.to(self.embed_tokens.weight.device)

    def reset(self):
        self.tree_mask = None

    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        # create causal mask
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape,
                # inputs_embeds.dtype,
                torch.float32,  # [MODIFIED] force to cast to float32
                device=inputs_embeds.device,
                past_key_values_length=past_key_values_length,
            )

        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            expanded_attn_mask = _expand_mask(attention_mask, torch.float32, tgt_len=input_shape[-1]).to(
                inputs_embeds.device
            )
            combined_attention_mask = (
                expanded_attn_mask if combined_attention_mask is None else expanded_attn_mask + combined_attention_mask
            )

        # [MODIFIED] add tree mask
        if hasattr(self, "tree_mask") and self.tree_mask is not None:
            tree_mask = self.tree_mask
            _, _, tree_shape0, tree_shape1 = tree_mask.shape
            combined_attention_mask[:, :, -tree_shape0:, -tree_shape1:][
                tree_mask == 0
                ] = torch.finfo(torch.float32).min

        return combined_attention_mask

    def forward(
            self,
            hidden_states,
            input_ids,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            std=None
    ):
        batch_size, seq_length, _ = hidden_states.shape
        seq_length_with_past = seq_length
        past_key_values_length = 0

        with torch.no_grad():
            inputs_embeds = self.embed_tokens(input_ids)
            # inputs_embeds = inputs_embeds.detach()

        # if std is not None:
        #     noise = torch.randn(inputs_embeds.size(),device=inputs_embeds.device) * std
        #     inputs_embeds=inputs_embeds+noise

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]
            seq_length_with_past = seq_length_with_past + past_key_values_length
        if position_ids is None:
            device = hidden_states.device if hidden_states is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        #position_ids=position_ids//4
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length_with_past), dtype=torch.bool, device=hidden_states.device
            )
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_length), hidden_states, past_key_values_length
        )

        # if self.gradient_checkpointing and self.training:
        #    if use_cache:
        #        use_cache = False

        # hidden_states=self.act(self.fc(torch.cat((inputs_embeds,hidden_states),dim=-1)))
        inputs_embeds = inputs_embeds.to(hidden_states.dtype)
        if hidden_states.shape[-1]!=inputs_embeds.shape[-1]:
            if self.input_norm is not None:
                hidden_states = self.input_norm(hidden_states)
            hidden_states = self.fc(hidden_states)
        # hidden_states = self.fc(hidden_states)

        all_hidden_states = () if output_hidden_states else None
        next_decoder_cache = () if use_cache else None
        past_key_value = past_key_values[0] if past_key_values is not None else None
        layer_outputs = self.midlayer(
            input_emb=inputs_embeds,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=True,
        )
        if use_cache:
            next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)
        hidden_states = layer_outputs[0]


        if use_cache:
            return hidden_states, next_decoder_cache

        return hidden_states

    def reset_kv(self):
        self.stable_kv = None

    def enable_draft_graph(self, widths, kv_buckets=(640, 1280, 2304)):
        """Capture Static-KV CUDA graphs for the single-layer EAGLE-3 draft step.

        Each graph executes: embed -> layernorm -> qkv -> RoPE -> static KV scatter ->
        SDPA (GQA bool mask) -> o_proj -> MLP -> norm -> lm_head -> log_softmax -> topk.
        Falls back transparently to eager forward if a runtime width or KV length is
        outside the captured set.
        """
        if getattr(self.config, "pretraining_tp", 1) != 1:
            return
        dev = self.embed_tokens.weight.device
        dtype = self.lm_head.weight.dtype
        attn = self.midlayer.self_attn
        mlp = self.midlayer.mlp
        n_heads, n_kv, hd = attn.num_heads, attn.num_key_value_heads, attn.head_dim
        max_kv = max(kv_buckets)
        # Ensure rotary cache covers max_kv on GPU
        if attn.rotary_emb.max_seq_len_cached < max_kv or attn.rotary_emb.cos_cached.device != dev:
            attn.rotary_emb._set_cos_sin_cache(max_kv, device=dev, dtype=dtype)
        cos_full = attn.rotary_emb.cos_cached[:, :, :max_kv, :].to(device=dev, dtype=dtype).contiguous()
        sin_full = attn.rotary_emb.sin_cached[:, :, :max_kv, :].to(device=dev, dtype=dtype).contiguous()

        k_buf = torch.zeros(1, n_kv, max_kv, hd, dtype=dtype, device=dev)
        v_buf = torch.zeros(1, n_kv, max_kv, hd, dtype=dtype, device=dev)
        arange_kv = torch.arange(max_kv, dtype=torch.long, device=dev)
        widths_sorted = sorted({int(w) for w in widths if int(w) > 0} | {int(self.top_k)})

        per_k = {}
        graphs = {}
        eye_bool = {}
        with torch.no_grad():
            for k in widths_sorted:
                in_h = torch.zeros(1, k, self.hidden_size, dtype=dtype, device=dev)
                in_ids = torch.zeros(1, k, dtype=torch.long, device=dev)
                in_pos = torch.zeros(1, k, dtype=torch.long, device=dev)
                in_widx = torch.arange(k, dtype=torch.long, device=dev)
                in_mask = torch.zeros(1, 1, k, max_kv, dtype=torch.bool, device=dev)
                in_mask[:, :, :, 0] = True  # valid non-empty mask row during capture
                eye_bool[k] = torch.eye(k, dtype=torch.bool, device=dev)[None, None]
                per_k[k] = (in_h, in_ids, in_pos, in_widx, in_mask)

                for B in kv_buckets:
                    k_view = k_buf[:, :, :B, :]
                    v_view = v_buf[:, :, :B, :]
                    m_view = in_mask[:, :, :, :B]
                    cos_b = cos_full[:, :, :B, :]
                    sin_b = sin_full[:, :, :B, :]

                    def _step(k=k, in_h=in_h, in_ids=in_ids, in_pos=in_pos, in_widx=in_widx,
                              k_view=k_view, v_view=v_view, m_view=m_view, cos_b=cos_b, sin_b=sin_b):
                        emb = self.embed_tokens(in_ids).to(in_h.dtype)
                        if self.midlayer.norm_before_residual:
                            h = self.midlayer.hidden_norm(in_h)
                            res = h
                        else:
                            res = in_h
                            h = self.midlayer.hidden_norm(in_h)
                        emb = self.midlayer.input_layernorm(emb)
                        cat = torch.cat((emb, h), dim=-1)
                        q = attn.q_proj(cat).view(1, k, n_heads, hd).transpose(1, 2)
                        kn = attn.k_proj(cat).view(1, k, n_kv, hd).transpose(1, 2)
                        vn = attn.v_proj(cat).view(1, k, n_kv, hd).transpose(1, 2)
                        q, kn = apply_rotary_pos_emb(q, kn, cos_b, sin_b, in_pos)
                        k_buf.index_copy_(2, in_widx, kn)
                        v_buf.index_copy_(2, in_widx, vn)
                        ao = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=m_view, enable_gqa=True)
                        ao = ao.transpose(1, 2).contiguous().view(1, k, n_heads * hd)
                        h = res + attn.o_proj(ao)
                        h = h + mlp(self.midlayer.post_attention_layernorm(h))
                        lp = self.logsoftmax(self.lm_head(self.norm(h[0])))
                        top = torch.topk(lp, k, dim=-1)
                        return h, top.indices, top.values

                    for _ in range(3):
                        _step()
                    torch.cuda.synchronize(dev)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        out_h, out_i, out_v = _step()
                    graphs[(k, B)] = (g, out_h, out_i, out_v)

        self._draft_graph = {
            "k_buf": k_buf, "v_buf": v_buf, "arange_kv": arange_kv,
            "kv_buckets": tuple(sorted(kv_buckets)), "max_kv": max_kv,
            "per_k": per_k, "graphs": graphs, "eye_bool": eye_bool,
            "cos_full": cos_full, "sin_full": sin_full,
        }
        self.use_draft_graph = True

    def disable_draft_graph(self):
        self.use_draft_graph = False

    @torch.no_grad()
    def topK_genrate(self, hidden_states, input_ids, head, logits_processor, depth=-1, total_token=-1, obs_tensor=None, policy_net=None, dyn_token_ffn=None, dyn_depth_ffn=None, dyn_width_ffn=None, dyn_size_ffn=None):
        dev = self.embed_tokens.weight.device
        input_ids = input_ids.to(hidden_states.device)
        total_tokens = total_token if total_token != -1 else self.total_tokens
        depth = depth if depth != -1 else self.depth

        sample_token = input_ids[:, -1]
        scores_list = []
        ss_token_list = []
        layer_expand_ks = []

        input_ids = input_ids[:, 1:]
        len_posi = input_ids.shape[1]
        initial_len_posi = len_posi
        self.reset()

        # Prefix EA forward → layer-1 candidates
        k = self.top_k
        if hasattr(self, "stable_kv") and self.stable_kv is not None:
            kv_len = self.stable_kv[0][0].shape[2]
            remaining = input_ids[:, kv_len:]
            if remaining.shape[1] > 0:
                out_hidden, past_kv = self(hidden_states, input_ids=remaining,
                                           past_key_values=self.stable_kv, use_cache=True)
            else:
                self.stable_kv = None
                out_hidden, past_kv = self(hidden_states, input_ids=input_ids, use_cache=True)
        else:
            out_hidden, past_kv = self(hidden_states, input_ids=input_ids, use_cache=True)
        self.stable_kv = past_kv
        last_hidden = out_hidden[:, -1]  # [1, H]

        last_headout = self.lm_head(self.norm(last_hidden))
        last_p = self.logsoftmax(last_headout)
        top = torch.topk(last_p, k, dim=-1)
        topk_index, topk_p = top.indices, top.values  # [1, K]
        layer1_scores = topk_p[0]  # [K]

        scores_list.append(layer1_scores[None])
        flat_parents_list = [torch.zeros(k, dtype=torch.long, device=dev)]
        total_candidates = k
        layer_expand_ks.append(k)
        if self.config.vocab_size == self.config.draft_vocab_size:
            ss_token_list.append(topk_index)
            current_ea_ids = topk_index[0]  # [K]
        else:
            ss_token_list.append(topk_index + self.d2t[topk_index])
            current_ea_ids = topk_index[0]  # [K] draft vocab indices

        current_ea_out_hidden = last_hidden[None].repeat(1, k, 1)  # [1, K, H]
        current_ea_fan_out = 1
        current_layer_scores = layer1_scores   # [K] cumulative (== local at layer 1)
        current_layer_local = layer1_scores    # [K] local log probs
        current_tree_mask = None
        cnet_step = 0
        N = 50

        def _fill_width_obs():
            # Lazily allocate pinned/GPU scratch buffers only when legacy eager width obs is used
            if getattr(self, "_width_obs_dev", None) != dev:
                self._obs_gpu = torch.zeros(1, 2 * N + 3, dtype=torch.float32, device=dev)
                self._scalars_pin = torch.zeros(3, dtype=torch.float32).pin_memory()
                self._scalars_np = self._scalars_pin.numpy()  # zero-copy view into pinned memory
                self._width_obs_dev = dev
            obs_gpu = self._obs_gpu
            # Top-N sorted scores, zero-padded when the layer has fewer than N (as rl_joint's _pad_sorted)
            n = min(N, current_layer_scores.numel())
            if n < N:
                obs_gpu[0, :2*N].zero_()
            obs_gpu[0, :n]    = torch.topk(current_layer_scores.float().reshape(-1), n).values
            obs_gpu[0, N:N+n] = torch.topk(current_layer_local.float().reshape(-1), n).values
            self._scalars_np[:] = (cnet_step, len_posi, total_candidates)
            obs_gpu[0, 2*N:2*N+3].copy_(self._scalars_pin, non_blocking=True)
            return obs_gpu

        # Wrappers with launch()/result() decide one layer ahead: the width for layer i+1 is
        # launched from layer i's obs and read back at layer i+1, so the host only waits on the
        # policy kernels while layer i's EA forward is still queued on the GPU.
        width_one_ahead = dyn_width_ffn is not None and hasattr(dyn_width_ffn, "launch") and not getattr(self, "no_pipeline", False)
        width_pending = False

        # Optional Static-KV CUDA-Graphed draft step engine (enabled via enable_draft_graph)
        dg = getattr(self, "_draft_graph", None) if getattr(self, "use_draft_graph", False) else None
        dg_active = False
        dg_tree_anc = None
        if dg is not None:
            L0 = past_kv[0][0].shape[2]
            if L0 < dg["max_kv"]:
                dg["k_buf"][:, :, :L0, :].copy_(past_kv[0][0])
                dg["v_buf"][:, :, :L0, :].copy_(past_kv[0][1])
                dg_cur_kv = L0
                dg_active = True

        for _ in range(depth):
            # DDD (Dynamic Depth Decoding, arXiv 2409.00142, Alg. 1): before draft step cnet_step+1, if it is in
            # ddd_steps, stop when log(sum over the top_k beam of exp(cumulative log-prob)) < ddd_x
            if getattr(self, "ddd_steps", None) and cnet_step + 1 in self.ddd_steps:
                _beam = torch.topk(current_layer_scores.reshape(-1).float(), min(self.top_k, current_layer_scores.numel())).values
                if torch.logsumexp(_beam, 0) < self.ddd_x:
                    break
            n_curr = current_layer_scores.shape[0]

            if width_one_ahead:
                if width_pending:
                    k = min(dyn_width_ffn.result(), n_curr)  # widths < top_k can leave fewer nodes than the next width
                    width_pending = False
                    if k == 0: break

                # decide widths at every layer after the first; nothing to decide after the last layer
                if cnet_step < depth - 1:
                    if hasattr(dyn_width_ffn, "launch_scores"):  # builds the width obs inside its CUDA graph
                        dyn_width_ffn.launch_scores(current_layer_scores, current_layer_local,
                                                    (cnet_step, len_posi, total_candidates))
                    else:
                        dyn_width_ffn.launch(_fill_width_obs())
                    width_pending = True

            elif dyn_width_ffn is not None and hasattr(dyn_width_ffn, "launch_scores"):
                # no_pipeline: this layer's width from this layer's scores, waited on before expanding
                dyn_width_ffn.launch_scores(current_layer_scores, current_layer_local,
                                            (cnet_step, len_posi, total_candidates))
                k = min(dyn_width_ffn.result(), n_curr)
                if k == 0: break

            elif dyn_width_ffn is not None:
                k = min(dyn_width_ffn(_fill_width_obs()), n_curr)
                if k == 0: break

            # Select top-k parents from current layer by cumulative score
            sel_idx = torch.topk(current_layer_scores, k, dim=-1).indices  # [k]
            parent_in_prev = sel_idx // current_ea_fan_out
            next_ea_hidden = current_ea_out_hidden[:, parent_in_prev]  # [1, k, H]

            draft_ids_sel = current_ea_ids.view(-1)[sel_idx]  # [k]
            if self.config.vocab_size == self.config.draft_vocab_size:
                next_input_ids = draft_ids_sel[None]
            else:
                next_input_ids = (draft_ids_sel + self.d2t[draft_ids_sel])[None]

            if dg_active and (k in dg["per_k"]) and (dg_cur_kv + k <= dg["max_kv"]):
                # Pick smallest KV bucket covering dg_cur_kv + k
                B = None
                for _b in dg["kv_buckets"]:
                    if _b >= dg_cur_kv + k:
                        B = _b
                        break
                in_h, in_ids, in_pos, in_widx, in_mask = dg["per_k"][k]
                in_mask[:, :, :, :L0].fill_(True)
                in_mask[:, :, :, dg_cur_kv:B].fill_(False)
                if dg_tree_anc is not None:
                    inherited_b = dg_tree_anc[:, :, parent_in_prev, :]
                    in_mask[:, :, :, L0:dg_cur_kv].copy_(inherited_b)
                    dg_tree_anc = torch.cat([inherited_b, dg["eye_bool"][k]], dim=3)
                else:
                    dg_tree_anc = dg["eye_bool"][k]
                in_mask[:, :, :, dg_cur_kv:dg_cur_kv + k].copy_(dg["eye_bool"][k])

                in_h.copy_(next_ea_hidden)
                in_ids.copy_(next_input_ids)
                in_pos.fill_(len_posi)
                in_widx.copy_(dg["arange_kv"][dg_cur_kv:dg_cur_kv + k])

                g, g_h, g_i, g_v = dg["graphs"][(k, B)]
                g.replay()
                out_hidden = g_h.clone()
                topk_index = g_i.clone()
                topk_p = g_v.clone()
                dg_cur_kv += k
                len_posi += 1
            else:
                if dg_active:
                    # Seamless fallback to eager if k was clamped outside graphed widths or KV exceeded max_kv
                    past_kv = ((dg["k_buf"][:, :, :dg_cur_kv, :].clone(),
                                dg["v_buf"][:, :, :dg_cur_kv, :].clone()),)
                    current_tree_mask = dg_tree_anc.float() if dg_tree_anc is not None else None
                    dg_active = False

                # Tree mask: each of the k selected nodes attends to its own ancestry chain
                if current_tree_mask is None:
                    new_tree_mask = torch.eye(k, device=dev)[None, None]
                else:
                    inherited = current_tree_mask[:, :, parent_in_prev]
                    new_tree_mask = torch.cat([inherited, torch.eye(k, device=dev)[None, None]], dim=3)
                current_tree_mask = new_tree_mask
                self.tree_mask = new_tree_mask

                pos_ids = len_posi + torch.zeros(k, device=dev, dtype=torch.long)
                out_hidden, past_kv = self(
                    next_ea_hidden, input_ids=next_input_ids,
                    past_key_values=past_kv, position_ids=pos_ids, use_cache=True,
                )
                len_posi += 1

                last_headout = self.lm_head(self.norm(out_hidden[0]))
                last_p = self.logsoftmax(last_headout)  # [k, vocab]
                top = torch.topk(last_p, k, dim=-1)
                topk_index, topk_p = top.indices, top.values  # [k, k]

            parent_scores = current_layer_scores[sel_idx]   # [k]
            cu_scores = topk_p + parent_scores[:, None]     # [k, k]

            if self.config.vocab_size == self.config.draft_vocab_size:
                ss_token_list.append(topk_index)
            else:
                ss_token_list.append(topk_index + self.d2t[topk_index])
            scores_list.append(cu_scores)

            sel_abs = total_candidates - n_curr + 1 + sel_idx  # [k] 1-indexed absolute parents
            flat_parents_list.append(sel_abs.repeat_interleave(k))
            total_candidates += k * k
            layer_expand_ks.append(k)

            current_layer_scores = cu_scores.view(-1)    # [k²] cumulative
            current_layer_local = topk_p.view(-1)        # [k²] local
            current_ea_out_hidden = out_hidden            # [1, k, H]
            current_ea_ids = topk_index                  # [k, k] draft vocab
            current_ea_fan_out = k
            cnet_step += 1

        # Finalization: concatenate scores once (shared by size policy and top-k selection)
        scores_cat = torch.cat([s.reshape(-1) for s in scores_list])

        # Size policy: override total_tokens (obs layout matches rl_joint _get_obs_size)
        _top_indices = None
        if dyn_size_ffn is not None:
            _cap = int(getattr(dyn_size_ffn, "top_n", 200))
            _n = min(scores_cat.shape[0], _cap)
            _top = torch.topk(scores_cat, _n)
            _top_vals, _top_indices = _top.values.float(), _top.indices
            if hasattr(dyn_size_ffn, "run_top200"):
                total_tokens = int(dyn_size_ffn.run_top200(_top_vals, _n, cnet_step, initial_len_posi))
            else:
                _smap = tuple(getattr(self, "size_map", (25, 50, 60, 75, 100, 125, 150, 175, 200)))
                _cache = getattr(self, "_smap_idx_cache", None)
                if _cache is None or _cache[0] != (_smap, _cap, dev):
                    _smap_idx = torch.tensor([min(T - 1, _cap - 1) for T in _smap], dtype=torch.long, device=dev)
                    self._smap_idx_cache = ((_smap, _cap, dev), _smap_idx)
                else:
                    _smap_idx = _cache[1]
                _size_obs = torch.zeros(_cap + 2 + len(_smap), dtype=torch.float32, device=dev)
                _size_obs[:_n] = _top_vals
                _size_obs[_cap] = cnet_step
                _size_obs[_cap + 1] = initial_len_posi
                _exp = torch.zeros(_cap, dtype=torch.float32, device=dev)
                _exp[:_n] = _top_vals.exp()  # zero beyond _n, so budgets above _n sum all candidates
                _size_obs[_cap + 2:] = torch.cumsum(_exp, 0).index_select(0, _smap_idx)
                total_tokens = int(dyn_size_ffn(_size_obs.unsqueeze(0)))

        # Finalization: select top-total_tokens by cumulative score, build tree
        ss_cat = torch.cat([s.reshape(-1) for s in ss_token_list])
        total_tokens = min(ss_cat.shape[0], total_tokens)
        if _top_indices is not None and total_tokens <= _top_indices.shape[0]:
            top_scores_index = torch.sort(_top_indices[:total_tokens]).values
        else:
            top_scores_index = torch.sort(torch.topk(scores_cat, total_tokens, dim=-1).indices).values

        draft_tokens = torch.cat((sample_token, ss_cat[top_scores_index]), dim=0)

        _flat_parents = torch.cat(flat_parents_list, dim=0)
        draft_parents = _flat_parents[top_scores_index].long()

        mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
        mask_index[draft_parents == 0] = -1
        mask_index = mask_index + 1

        if getattr(self, "fast_tree_finalization", False):
            # Fast L1-cache NumPy bool tree_mask + retrieve_indices (4x smaller H2D transfer, ~5x faster on T>=127)
            mask_index_np = mask_index.cpu().numpy()
            mask_index_list = mask_index_np.tolist()
            n1 = total_tokens + 1
            tm_np = np.zeros((n1, n1), dtype=np.bool_)
            tm_np[:, 0] = True
            idx_diag = np.arange(n1)
            tm_np[idx_diag, idx_diag] = True
            for i in range(total_tokens):
                tm_np[i + 1] |= tm_np[mask_index_list[i]]
            tp_np = tm_np.sum(axis=1, dtype=np.int64) - 1
            tree_mask = torch.from_numpy(tm_np)[None, None]
            tree_position_ids = torch.from_numpy(tp_np).to(hidden_states.device, non_blocking=True)
            draft_tokens = draft_tokens[None]
            max_depth = int(tp_np.max()) + 1
            position_ids_list = tp_np.tolist()
        else:
            mask_index_list = mask_index.tolist()
            tree_mask = torch.eye(total_tokens + 1).bool()
            tree_mask[:, 0] = True
            for i in range(total_tokens):
                tree_mask[i + 1].add_(tree_mask[mask_index_list[i]])
            tree_position_ids = torch.sum(tree_mask, dim=1) - 1
            tree_mask = tree_mask.float()[None, None]
            draft_tokens = draft_tokens[None]
            max_depth = int(torch.max(tree_position_ids).item()) + 1
            position_ids_list = tree_position_ids.tolist()
            tree_position_ids = tree_position_ids.to(hidden_states.device)

        del flat_parents_list, scores_list, ss_token_list, draft_parents

        noleaf_set = set(mask_index_list)
        noleaf_num = len(noleaf_set) - 1
        leaf_num = total_tokens - noleaf_num

        retrieve_indices = [[-1] * max_depth for _ in range(leaf_num)]
        rid = 0
        for i in range(total_tokens + 1):
            if i not in noleaf_set:
                cid = i
                d = position_ids_list[i]
                for j in reversed(range(d + 1)):
                    retrieve_indices[rid][j] = cid
                    cid = mask_index_list[cid - 1]
                rid += 1

        if logits_processor is not None:
            maxitem = total_tokens + 5
            retrieve_indices = sorted(retrieve_indices,
                                      key=lambda lst: [x if x >= 0 else maxitem for x in lst])

        retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
        del mask_index, mask_index_list, noleaf_set, noleaf_num, leaf_num, max_depth, rid

        return draft_tokens, retrieve_indices, tree_mask, tree_position_ids, cnet_step, total_tokens, layer_expand_ks

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    config = EConfig.from_pretrained('config.json')
    model = Model(config, load_emb=False)
    print(model)
