# An independent small causal LM as the drafter (e.g. Qwen3-0.6B for Qwen3-8B; same tokenizer, full vocabulary).
# Subclasses cnets.Model so the tree drafting (topK_genrate), the RL env and the width/size policies run unchanged;
# only forward() differs: input_ids go through all decoder layers of the small model with legacy (k, v) tuple caches
# and the same causal + tree mask (self.tree_mask), while the target hidden states (EAGLE features) are ignored.
#
# EAGLE feeds the drafter input_ids[:, 1:] with positions shifted down by one (RoPE is relative, so the shift is
# harmless), but token 0 (Qwen's <|im_start|>, the attention sink) would never be seen. We keep its KV separately as a
# "sink" at position -1 (exactly the full sequence, shifted), prepended inside attention but never returned in the
# cache, so the cache lengths EAGLE uses for bookkeeping are unchanged.
import math
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from .cnets import Model


class StandaloneDraftModel(Model):
    def __init__(self, draft_path, total_tokens=63, depth=5, top_k=8, threshold=1.0, sink_token="<|im_start|>"):
        nn.Module.__init__(self)  # skip Model.__init__ (no EAGLE midlayer / fc)
        lm = AutoModelForCausalLM.from_pretrained(draft_path, torch_dtype=torch.float16)
        config = lm.config
        config.draft_vocab_size = config.vocab_size  # full vocabulary: cnets/rl_joint use token ids directly
        self.config = config
        self.gradient_checkpointing = False
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.lm = lm.model
        self.embed_tokens = lm.model.embed_tokens
        self.norm = lm.model.norm
        self.lm_head = lm.lm_head
        self.logsoftmax = nn.LogSoftmax(dim=-1)
        self.input_norm = None
        self.cpu_executer = ThreadPoolExecutor(max_workers=1)
        self.top_k = top_k
        self.total_tokens = total_tokens - 1
        self.depth = depth
        self.threshold = math.log(threshold)
        self.hidden_size = config.hidden_size
        self.register_buffer("d2t", torch.zeros(config.vocab_size, dtype=torch.long))  # unused (full vocab)
        self.register_buffer("t2d", torch.zeros(config.vocab_size, dtype=torch.bool))
        self.sink_id = AutoTokenizer.from_pretrained(draft_path).convert_tokens_to_ids(sink_token)
        self._sink = None
        for p in self.parameters():
            p.requires_grad = False

    def _layers(self, x, position_ids, mask, past, sink=None):
        bsz, seq = x.shape[:2]
        cos, sin = self.lm.rotary_emb(x, position_ids)
        new = ()
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            shp = (bsz, seq, -1, a.head_dim)
            q = a.q_norm(a.q_proj(h).view(shp)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(shp)).transpose(1, 2)
            v = a.v_proj(h).view(shp).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past is not None:
                k = torch.cat([past[i][0], k], dim=2)
                v = torch.cat([past[i][1], v], dim=2)
            new += ((k, v),)
            ka, va = (k, v) if sink is None else (torch.cat([sink[i][0], k], 2), torch.cat([sink[i][1], v], 2))
            ka, va = repeat_kv(ka, a.num_key_value_groups), repeat_kv(va, a.num_key_value_groups)
            w = torch.matmul(q.float(), ka.float().transpose(2, 3)) * a.scaling
            if mask is not None:
                w = w + mask
            o = torch.matmul(torch.softmax(w, dim=-1).to(va.dtype), va).transpose(1, 2).reshape(bsz, seq, -1)
            x = x + a.o_proj(o)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x, new

    def forward(self, hidden_states, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                return_dict=None, std=None):
        bsz, seq = input_ids.shape
        dev = self.embed_tokens.weight.device
        input_ids = input_ids.to(dev)
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq, dtype=torch.long, device=dev)[None]
        else:
            position_ids = position_ids.view(-1, seq).long().to(dev)
        if past_key_values is None or self._sink is None:  # fresh prefix: (re)compute the sink token's KV
            sid = torch.tensor([[self.sink_id]], device=dev)
            _, self._sink = self._layers(self.embed_tokens(sid), torch.tensor([[-1]], device=dev), None, None)
        x = self.embed_tokens(input_ids)
        mask = self._prepare_decoder_attention_mask(  # float32 causal (+ tree) mask over [past + new]
            torch.ones((bsz, past_len + seq), dtype=torch.bool, device=dev), (bsz, seq), x, past_len)
        mask = torch.cat([torch.zeros(*mask.shape[:-1], 1, dtype=mask.dtype, device=dev), mask], dim=-1)  # sink visible
        x, new = self._layers(x, position_ids, mask, past_key_values, self._sink)
        return (x, new) if use_cache else x
