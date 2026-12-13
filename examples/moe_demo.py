#!/usr/bin/env python3
"""MoE demo: router behavior, load balancing, capacity dropping.

Author: Daniel Vázquez · jdanvz.com
Run: python3 examples/moe_demo.py   (needs torch)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from lmfs.config import ModelConfig
from lmfs.model import LanguageModel
from lmfs.moe import MixtureOfExperts


def main():
    torch.manual_seed(0)
    moe = MixtureOfExperts(d_model=64, d_ff=128, num_experts=8, top_k=2,
                           capacity_factor=1.25)
    x = torch.randn(2, 32, 64)                      # 64 tokens
    y, aux = moe(x)
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}")
    print(f"capacity per expert: {moe.capacity(64)} assignments "
          f"(64 tokens x top-2 / 8 experts x 1.25)")
    print(f"load-balancing aux loss: {aux.item():.3f} "
          f"(1.000 = perfectly uniform routing)")
    print(f"dropped assignments: {moe.last_dropped}")

    # Padding tokens are never routed and come back zero.
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[:, 24:] = False
    y2, _ = moe(x, mask=mask)
    print(f"padding rows are zero: {bool((y2[:, 24:] == 0).all())}")

    # Full model with MoE layers vs dense: params grow, active params don't.
    dense = ModelConfig(vocab_size=512, d_model=128, n_layers=4, n_heads=4,
                        n_kv_heads=2, max_seq_len=256)
    sparse = ModelConfig(vocab_size=512, d_model=128, n_layers=4, n_heads=4,
                         n_kv_heads=2, max_seq_len=256, use_moe=True,
                         num_experts=8, moe_top_k=2)
    model = LanguageModel(sparse)
    idx = torch.randint(0, 512, (2, 16))
    logits, loss, _ = model(idx, idx)
    print(f"dense params:  {dense.num_params() / 1e6:.2f}M "
          f"(active {dense.active_params() / 1e6:.2f}M)")
    print(f"MoE params:    {sparse.num_params() / 1e6:.2f}M "
          f"(active {sparse.active_params() / 1e6:.2f}M per token)")
    print(f"MoE forward: logits {tuple(logits.shape)}, "
          f"loss {loss.item():.3f} (includes 0.01 x aux "
          f"{model.last_aux_loss.item():.3f})")


if __name__ == "__main__":
    main()
