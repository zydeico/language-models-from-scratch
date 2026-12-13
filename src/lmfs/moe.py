"""Mixture-of-Experts (MoE) feed-forward layer.

Intuition: a dense MLP is one generalist who must handle every token.
MoE hires E specialists (experts) and a receptionist (the router).
Each token visits only its top-k specialists, so total parameters
(capacity/knowledge) grow with E while per-token compute stays ~flat.
That is the DeepSeek/Mixtral trick: a 47B-parameter model that spends
like a ~13B dense one per token.

Math:
    router logits   g = x W_r                      (tokens x E)
    probs           p = softmax(g)
    top-k experts   S(x) = argtopk(p, k), gates renormalized over S
    output          y = sum_{i in S(x)} gate_i * Expert_i(x)

Load balancing (Switch Transformer auxiliary loss): without it the
router collapses onto one favorite expert and the rest never train.
    L_bal = E * sum_i f_i * P_i
    f_i = fraction of token-expert assignments sent to expert i
    P_i = mean router probability for expert i
L_bal is minimized (=1) when assignments are uniform. The training
loss adds moe_aux_loss_coef * L_bal (see model.py).

Capacity: each expert accepts at most
    capacity = ceil(capacity_factor * tokens * k / E)
assignments per forward pass. Overflow tokens are *dropped* for that
expert (their contribution from it is zero; the residual stream still
carries them). capacity_factor=1.25 is the usual training compromise;
use a larger factor (or inf via a big number) at inference to avoid
dropping. Padding tokens (mask=False) are never routed.

Author: Daniel Vázquez · jdanvz.com
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """One SwiGLU MLP expert: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MixtureOfExperts(nn.Module):
    """Top-k MoE FFN. forward(x, mask=None) -> (y, aux_loss).

    x: (..., d_model). mask: optional bool tensor (...,) where False
    marks padding tokens that must not be routed (output zero there).
    """

    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8,
                 top_k: int = 2, capacity_factor: float = 1.25):
        super().__init__()
        assert 1 <= top_k <= num_experts, "top_k must be in [1, num_experts]"
        self.d_model, self.num_experts = d_model, num_experts
        self.top_k, self.capacity_factor = top_k, capacity_factor
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [Expert(d_model, d_ff) for _ in range(num_experts)])
        self.last_aux_loss: torch.Tensor | None = None
        self.last_dropped = 0

    def capacity(self, n_tokens: int) -> int:
        return max(1, math.ceil(
            self.capacity_factor * n_tokens * self.top_k / self.num_experts))

    def forward(self, x, mask=None):
        shape = x.shape
        flat = x.reshape(-1, self.d_model)                # (T, d)
        n_tokens = flat.shape[0]
        if mask is None:
            valid = torch.ones(n_tokens, dtype=torch.bool, device=x.device)
        else:
            valid = mask.reshape(-1).to(torch.bool)

        logits = self.router(flat)                        # (T, E)
        probs = F.softmax(logits.float(), dim=-1)
        top_probs, top_idx = torch.topk(probs, self.top_k, dim=-1)  # (T, k)
        gates = top_probs / top_probs.sum(dim=-1, keepdim=True)     # renorm

        # Load-balancing auxiliary loss (Switch): E * sum_i f_i P_i.
        assignments = F.one_hot(top_idx, self.num_experts).float()  # (T,k,E)
        if valid.any():
            f = (assignments[valid].sum(dim=(0, 1))
                 / (valid.sum() * self.top_k))
            p_mean = probs[valid].mean(dim=0)
        else:
            f = assignments.sum(dim=(0, 1)) / max(1, n_tokens * self.top_k)
            p_mean = probs.mean(dim=0)
        aux_loss = self.num_experts * (f * p_mean).sum()
        self.last_aux_loss = aux_loss

        out = torch.zeros_like(flat)
        capacity = self.capacity(int(valid.sum().item()) or n_tokens)
        dropped = 0
        for e in range(self.num_experts):
            # Which (token, slot) pairs chose expert e?
            token_idx, slot_idx = (top_idx == e).nonzero(as_tuple=True)
            keep = valid[token_idx]
            token_idx, slot_idx = token_idx[keep], slot_idx[keep]
            if token_idx.numel() == 0:
                continue
            if token_idx.numel() > capacity:
                # Keep the highest-gate assignments; drop the rest.
                order = gates[token_idx, slot_idx].argsort(descending=True)
                dropped += int(token_idx.numel() - capacity)
                order = order[:capacity]
                token_idx, slot_idx = token_idx[order], slot_idx[order]
            expert_out = self.experts[e](flat[token_idx])
            weighted = expert_out * gates[token_idx, slot_idx].to(x.dtype).unsqueeze(-1)
            out.index_add_(0, token_idx, weighted)
        self.last_dropped = dropped
        return out.reshape(shape), aux_loss

    def extra_repr(self):
        return (f"d_model={self.d_model}, experts={self.num_experts}, "
                f"top_k={self.top_k}, capacity_factor={self.capacity_factor}")
