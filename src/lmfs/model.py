"""Decoder-only transformer: RoPE + GQA + RMSNorm + SwiGLU + KV cache.

Intuition: each layer is a reading club. Attention lets every word look
back at earlier words and decide which ones matter ("it" -> "the cat").
The MLP then thinks about what was gathered. Stack 24-80 clubs and the
model can predict the next word astonishingly well.

Math (one attention head):
    Q = X Wq,  K = X Wk,  V = X Wv
    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_head) + causal_mask) V
The 1/sqrt(d) keeps dot products from growing with dimension, which would
saturate softmax and kill gradients.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import ModelConfig
from .yarn import yarn_frequencies, yarn_attention_factor

class RMSNorm(nn.Module):
    """Normalize by root-mean-square only (no mean centering, no bias).
    y = x / sqrt(mean(x^2) + eps) * g   -- cheaper than LayerNorm, works as well."""
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__(); self.weight = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def rope_tables(seq_len: int, head_dim: int, theta: float, device, dtype,
                yarn_scale: float = 1.0, yarn_original_max_seq_len: int = 4096):
    """Rotary embeddings: rotate pairs of Q/K dimensions by angle pos*theta_i.
    Relative distance falls out of the geometry: q_m . k_n depends on m-n.
    With yarn_scale > 1, frequencies get YaRN NTK-by-parts scaling for
    long context (src/lmfs/yarn.py, docs/14-flash-attention-yarn.md)."""
    if yarn_scale > 1.0:
        freqs = torch.tensor(
            yarn_frequencies(head_dim, theta, yarn_scale,
                             yarn_original_max_seq_len),
            device=device, dtype=torch.float32)
    else:
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len, device=device).float(), freqs)
    return angles.cos().to(dtype), angles.sin().to(dtype)

def apply_rope(x, cos, sin):
    # x: (B, heads, T, head_dim); rotate even/odd pairs
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out

class Attention(nn.Module):
    """Grouped-query attention: many query heads share fewer K/V heads,
    shrinking the KV cache (350M preset: 24,576 bytes/token in bf16)."""
    def __init__(self, cfg: ModelConfig):
        super().__init__(); self.cfg = cfg
        d, kv = cfg.d_model, cfg.n_kv_heads * cfg.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv, bias=False)
        self.v_proj = nn.Linear(d, kv, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
    def forward(self, x, cos, sin, kv_cache=None):
        B, T, _ = x.shape; cfg = self.cfg
        q = self.q_proj(x).view(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is not None:
            pk, pv = kv_cache
            k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
        new_cache = (k, v)
        # repeat KV heads to match query heads (GQA)
        rep = cfg.n_heads // cfg.n_kv_heads
        k_r = k.repeat_interleave(rep, dim=1); v_r = v.repeat_interleave(rep, dim=1)
        # SDPA dispatches to FlashAttention on CUDA (fp16/bf16), a fused
        # kernel on MPS, and the math fallback on CPU. See
        # docs/14-flash-attention-yarn.md for backend selection/verification.
        scale = yarn_attention_factor(cfg.yarn_scale) / math.sqrt(cfg.head_dim)
        y = F.scaled_dot_product_attention(
            q, k_r, v_r, is_causal=(T > 1 and kv_cache is None), scale=scale)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, cfg.d_model)), new_cache

class SwiGLU(nn.Module):
    """MLP with a gate: down( silu(gate(x)) * up(x) ). The gate decides how
    much of each feature passes -- a learned dimmer switch per neuron."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm, self.mlp_norm = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        if cfg.use_moe:
            from .moe import MixtureOfExperts
            self.mlp = MixtureOfExperts(
                cfg.d_model, cfg.d_ff, num_experts=cfg.num_experts,
                top_k=cfg.moe_top_k, capacity_factor=cfg.moe_capacity_factor)
        else:
            self.mlp = SwiGLU(cfg)
        self.last_aux_loss = None
    def forward(self, x, cos, sin, kv_cache=None):
        a, cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + a
        h = self.mlp_norm(x)
        if isinstance(self.mlp, SwiGLU):
            self.last_aux_loss = None
            return x + self.mlp(h), cache
        y, aux = self.mlp(h)          # MoE returns load-balancing loss
        self.last_aux_loss = aux
        return x + y, cache

class LanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__(); self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, idx, targets=None, kv_caches=None):
        B, T = idx.shape
        offset = kv_caches[0][0].shape[2] if kv_caches else 0
        cos, sin = rope_tables(offset + T, self.cfg.head_dim, self.cfg.rope_theta,
                               idx.device, self.embed.weight.dtype,
                               yarn_scale=self.cfg.yarn_scale,
                               yarn_original_max_seq_len=self.cfg.yarn_original_max_seq_len)
        cos, sin = cos[offset:], sin[offset:]
        x = self.embed(idx); new_caches = []
        for i, layer in enumerate(self.layers):
            x, cache = layer(x, cos, sin, kv_caches[i] if kv_caches else None)
            new_caches.append(cache)
        logits = self.lm_head(self.final_norm(x))
        aux = [layer.last_aux_loss for layer in self.layers
               if layer.last_aux_loss is not None]
        self.last_aux_loss = (torch.stack(aux).mean() if aux else None)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.last_aux_loss is not None:
                loss = loss + self.cfg.moe_aux_loss_coef * self.last_aux_loss
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temperature=0.8, top_k=40):
        """Autoregressive decoding with KV cache: each new token costs one
        forward pass over 1 position instead of re-reading the whole prompt."""
        self.eval(); caches = None
        for _ in range(max_new_tokens):
            step = idx if caches is None else idx[:, -1:]
            logits, _, caches = self(step, kv_caches=caches)
            logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1) if temperature > 0 else probs.argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
