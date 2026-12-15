# GPT-OSS (e.g. openai/gpt-oss-20b) with the EAGLE KV-cache interface used by ea_model / utils / rl_joint:
#   - past_key_values: per-layer [KVCache(k), KVCache(v)] from kv_cache.initialize_past_key_values (k.cat / v.cat)
#   - self.tree_mask: EAGLE tree attention mask over the trailing tree tokens
#   - outputs["hidden_states"]: the EAGLE-3 auxiliary hidden states (input of layers 2, L//2, L-3, as in vLLM)
# Norms, rotary embedding and the MoE block (router + experts) are transformers' own GptOss classes, so the MXFP4
# quantizer swaps in Mxfp4GptOssExperts exactly as for GptOssForCausalLM. Attention is transformers' eager GPT-OSS
# attention (learned sinks), with one explicit additive mask per layer: causal + tree, plus the 128-token sliding
# window on "sliding_attention" layers, computed from real positions so that tree tokens are windowed correctly.
# Requires transformers >= 4.55 (env mg_gptoss).
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssMLP,
    GptOssPreTrainedModel,
    GptOssRMSNorm,
    GptOssRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)


class GptOssAttention(nn.Module):
    def __init__(self, config: GptOssConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        self.sinks = nn.Parameter(torch.empty(config.num_attention_heads))

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_value=None):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_value is not None:
            k = past_key_value[0].cat(k, dim=2)
            v = past_key_value[1].cat(v, dim=2)

        # transformers' eager GPT-OSS attention (gpt_oss.modeling_gpt_oss.eager_attention_forward), learned sinks
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)
        attn = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        attn = attn + attention_mask[:, :, :, : k.shape[-2]].to(attn.device)
        sinks = self.sinks.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], -1)
        logits = torch.cat([attn, sinks], dim=-1)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        probs = F.softmax(logits, dim=-1, dtype=logits.dtype)[..., :-1]
        out = torch.matmul(probs, v).transpose(1, 2).contiguous()
        return self.o_proj(out.reshape(*input_shape, -1).contiguous())


class GptOssDecoderLayer(nn.Module):  # same name as transformers' (device_map _no_split_modules)
    def __init__(self, config: GptOssConfig, layer_idx: int):
        super().__init__()
        self.self_attn = GptOssAttention(config=config, layer_idx=layer_idx)
        self.mlp = GptOssMLP(config)
        self.input_layernorm = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward(self, hidden_states, attention_mask, position_embeddings, past_key_value=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask, past_key_value)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, _ = self.mlp(hidden_states)  # (hidden, router_scores)
        return residual + hidden_states


class GptOssModel(GptOssPreTrainedModel):
    def __init__(self, config: GptOssConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([GptOssDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GptOssRotaryEmbedding(config=config)
        n = config.num_hidden_layers
        self.aux_layers = {2, n // 2, n - 3}  # EAGLE-3 / vLLM default
        self.tree_mask = None
        self.post_init()

    def _masks(self, position_ids, past_len, q_len, dtype, device):
        """Additive masks [1, 1, q_len, past_len + q_len] for full and sliding layers."""
        neg = torch.finfo(dtype).min
        allowed = torch.ones(q_len, past_len + q_len, dtype=torch.bool, device=device)
        allowed[:, past_len:] = torch.tril(allowed[:, past_len:])  # causal among new tokens
        if self.tree_mask is not None:
            tm = self.tree_mask[0, 0].to(device) != 0
            t = tm.shape[-1]
            allowed[-t:, -t:] = allowed[-t:, -t:] & tm
        full = torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill(~allowed, neg)[None, None]
        # sliding window on real positions: cache holds accepted tokens 0..past_len-1 contiguously, new tokens use
        # their (tree) position ids; a key is visible if q_pos - k_pos < window (transformers' semantics)
        q_pos = position_ids[0].to(device)
        k_pos = torch.cat([torch.arange(past_len, device=device), q_pos])
        in_win = (q_pos[:, None] - k_pos[None, :]) < self.config.sliding_window
        sliding = torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill(~(allowed & in_win), neg)[None, None]
        return {"full_attention": full, "sliding_attention": sliding}

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        bsz, q_len = inputs_embeds.shape[:2]
        assert bsz == 1, "EAGLE KV path is batch size 1"
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + q_len, device=inputs_embeds.device)[None]
        else:
            position_ids = position_ids.view(-1, q_len).long()
        masks = self._masks(position_ids, past_len, q_len, inputs_embeds.dtype, inputs_embeds.device)
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        aux = ()
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_layers:
                aux += (hidden_states,)
            hidden_states = layer(hidden_states, masks[layer.attention_type], position_embeddings,
                                  past_key_values[idx] if past_key_values is not None else None)
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, hidden_states=aux)


class GptOssForCausalLM(GptOssPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = GptOssModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        out = self.model(input_ids=input_ids, past_key_values=past_key_values, position_ids=position_ids,
                         inputs_embeds=inputs_embeds)
        return CausalLMOutputWithPast(logits=self.lm_head(out.last_hidden_state), hidden_states=out.hidden_states)
