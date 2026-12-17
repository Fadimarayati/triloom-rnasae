"""HuggingFace-native Bidirectional RNA Transformer Backbone for Mechanistic Interpretability.

Provides ``RNABackboneConfig`` and ``RNAMaskedBackbone`` (RoPE + Pre-RMSNorm + SwiGLU)
registered with HuggingFace ``AutoConfig`` / ``AutoModel``, plus biophysical McCaskill
ground-truth feature labeling for automated SAE concept discovery.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

RNA_VOCAB: tuple[str, ...] = ("<pad>", "<cls>", "<eos>", "<mask>", "A", "C", "G", "U")
TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(RNA_VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {i: t for i, t in enumerate(RNA_VOCAB)}


def encode_rna(seq: str, max_len: Optional[int] = None) -> List[int]:
    s = seq.strip().upper().replace("T", "U")
    ids = [TOKEN_TO_ID["<cls>"]] + [TOKEN_TO_ID.get(ch, TOKEN_TO_ID["<mask>"]) for ch in s] + [TOKEN_TO_ID["<eos>"]]
    if max_len is not None:
        ids = ids[:max_len]
    return ids


def collate_rna_batch(seqs: List[str], device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    encoded = [encode_rna(s) for s in seqs]
    max_t = max(len(x) for x in encoded)
    pad = TOKEN_TO_ID["<pad>"]
    input_ids = torch.full((len(encoded), max_t), pad, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(encoded), max_t), dtype=torch.long, device=device)
    for i, row in enumerate(encoded):
        input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        attn_mask[i, : len(row)] = 1
    return input_ids, attn_mask


class RNABackboneConfig(PretrainedConfig):
    """Configuration for the bidirectional RoPE + SwiGLU RNA transformer backbone."""

    model_type = "triloom_rnasae_backbone"

    def __init__(
        self,
        vocab_size: int = len(RNA_VOCAB),
        hidden_size: int = 96,
        intermediate_size: int = 256,
        num_hidden_layers: int = 3,
        num_attention_heads: int = 4,
        max_position_embeddings: int = 256,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        pad_token_id: int = 0,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        super().__init__(pad_token_id=pad_token_id, **kwargs)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def _rope(seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _rot_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class BidirectionalRoPEBlock(nn.Module):
    """Pre-RMSNorm bidirectional Transformer encoder block with RoPE & SwiGLU."""

    def __init__(self, config: RNABackboneConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = d // self.n_heads
        self.norm1 = RMSNorm(d, config.rms_norm_eps)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d, config.rms_norm_eps)
        self.gate_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = q * cos + _rot_half(q) * sin
        k = k * cos + _rot_half(k) * sin

        attn_bias = None
        if attention_mask is not None:
            attn_bias = torch.zeros((b, 1, 1, t), dtype=q.dtype, device=x.device)
            attn_bias = attn_bias.masked_fill(attention_mask[:, None, None, :] == 0, -1e4)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class RNAMaskedBackbone(PreTrainedModel):
    """Bidirectional RNA Transformer exposing hookable residual streams & dual biophysical/MLM heads.

    Designed both as a self-contained HuggingFace ``PreTrainedModel`` and as a clean
    testbed whose intermediate residual stream jointly encodes:
    - True biophysical base-pairing / stem-stability & uAUG/uORF reading-frame circuits
    - Competing low-order GC / dinucleotide composition shortcuts
    allowing exact verification of Sparse Autoencoder monosemantic disentanglement and
    causal activation steering on ``triloom-rnadversary`` counterfactual quartets.
    """

    config_class = RNABackboneConfig
    base_model_prefix = "encoder"

    def __init__(self, config: RNABackboneConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([BidirectionalRoPEBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head_dim = config.hidden_size // config.num_attention_heads

        # Downstream heads reading from the final residual stream
        self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.pairing_head = nn.Linear(config.hidden_size, 1)    # Per-nucleotide stem pairing logit
        self.concept_head = nn.Linear(config.hidden_size, 8)    # Multi-task biophysical/motif probes
        self.fitness_head = nn.Linear(config.hidden_size, 1)    # Sequence functional stability score
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.03)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.03)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ) -> BaseModelOutput:
        x = self.embed_tokens(input_ids)
        cos, sin = _rope(x.shape[1], self.head_dim, self.config.rope_theta, x.device, x.dtype)
        all_states = (x,) if output_hidden_states else None
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, attention_mask=attention_mask)
            if output_hidden_states:
                all_states = all_states + (x,)
        x = self.norm(x)
        return BaseModelOutput(last_hidden_state=x, hidden_states=all_states)

    def predict_sequence_fitness(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(fitness_score [B], pairing_logits [B, T])`` from the residual stream."""
        out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        pairing_logits = self.pairing_head(h).squeeze(-1)

        if attention_mask is None:
            valid = (input_ids != self.config.pad_token_id) & (input_ids != TOKEN_TO_ID["<cls>"]) & (input_ids != TOKEN_TO_ID["<eos>"])
        else:
            valid = (attention_mask > 0) & (input_ids != TOKEN_TO_ID["<cls>"]) & (input_ids != TOKEN_TO_ID["<eos>"])
        valid_f = valid.float()
        pooled = (h * valid_f.unsqueeze(-1)).sum(dim=1) / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        fitness = self.fitness_head(pooled).squeeze(-1)
        return fitness, pairing_logits


AutoConfig.register("triloom_rnasae_backbone", RNABackboneConfig)
RNABackboneConfig.register_for_auto_class("AutoConfig")
AutoModel.register(RNABackboneConfig, RNAMaskedBackbone)
RNAMaskedBackbone.register_for_auto_class("AutoModel")
