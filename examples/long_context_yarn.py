#!/usr/bin/env python3
"""YaRN worked example: extend a 4k-context model to 32k (scale 8).

Author: Daniel Vázquez · jdanvz.com
Run: python3 examples/long_context_yarn.py   (pure math; torch optional)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from lmfs.yarn import yarn_attention_factor, yarn_summary


def main():
    original, target = 4096, 32768
    scale = target / original
    print(f"Extending context {original} -> {target} (YaRN scale s={scale:.0f})")
    print(f"Attention sharpening factor: {yarn_attention_factor(scale):.3f}")
    print()
    print(f"{'pair':>4} {'wavelength':>12} {'rotations/4k':>13} "
          f"{'gamma':>6}  mode")
    for row in yarn_summary(head_dim=64, theta=10000.0, scale=scale,
                            original_max_seq_len=original):
        print(f"{row['pair']:>4} {row['wavelength']:>12.1f} "
              f"{row['rotations_in_window']:>13.2f} {row['gamma']:>6.2f}  "
              f"{row['mode']}")
    print()
    print("High-frequency pairs (top) keep their speed: local order is")
    print("unchanged. Low-frequency pairs (bottom) slow down 8x, so a")
    print("32k position rotates them only as far as 4k used to. Middle")
    print("pairs blend. Then fine-tune briefly on long documents:")
    print()
    print("    cfg = ModelConfig(..., max_seq_len=32768, yarn_scale=8.0,")
    print("                      yarn_original_max_seq_len=4096)")
    print()
    try:
        import torch
        from lmfs.config import ModelConfig
        from lmfs.model import LanguageModel

        cfg = ModelConfig(vocab_size=512, d_model=128, n_layers=2, n_heads=4,
                          n_kv_heads=2, max_seq_len=32768, yarn_scale=8.0,
                          yarn_original_max_seq_len=4096)
        model = LanguageModel(cfg)
        idx = torch.randint(0, 512, (1, 64))
        logits, _, _ = model(idx)
        print(f"torch check: YaRN model forward ok, logits {tuple(logits.shape)}")
    except ImportError:
        print("(torch not installed: skipped the model forward check)")


if __name__ == "__main__":
    main()
