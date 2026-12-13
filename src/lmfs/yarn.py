"""YaRN: RoPE frequency scaling for long context (pure math, no torch).

Intuition: RoPE rotates each pair of dimensions at its own speed.
High-frequency pairs spin fast and encode *local* order ("the word
right before me"); low-frequency pairs spin slowly and encode *global*
position ("we are near the start of the document"). If you simply run
a 4k-trained model at 32k, the slow pairs rotate to angles they never
saw in training and attention falls apart.

YaRN (Peng et al. 2023, "YaRN: Efficient Context Window Extension")
fixes this with NTK-by-parts interpolation:

- High-frequency dimensions (short wavelength): leave them alone
  (extrapolation). They already cycle many times inside 4k, so 32k
  angles are familiar.
- Low-frequency dimensions (long wavelength): divide the frequency
  by the scale factor s (interpolation), so 32k positions map back
  into the angle range seen at 4k.
- Middle dimensions: blend smoothly with a ramp gamma(r), where
  r = original_length / wavelength is how many full rotations that
  dimension makes inside the original window.

    gamma(r) = 0                      if r < beta_slow   (interpolate)
             = 1                      if r > beta_fast   (extrapolate)
             = (r - beta_slow) / (beta_fast - beta_slow)   otherwise
    freq'    = (1 - gamma) * freq / s + gamma * freq

YaRN also scales attention logits by a temperature factor
sqrt(1/t) with t = 0.1 * ln(s) + 1, counteracting the entropy growth
of attention over longer sequences (sharper attention at 32k).

Worked example (4k -> 32k, s = 8, head_dim = 64, theta = 10000):
see examples/long_context_yarn.py and docs/14-flash-attention-yarn.md.

Author: Daniel Vázquez · jdanvz.com
"""
from __future__ import annotations

import math

BETA_FAST = 32.0   # dimensions rotating >32x in-window: extrapolate
BETA_SLOW = 1.0    # dimensions rotating <1x in-window: interpolate


def base_frequencies(head_dim: int, theta: float = 10000.0) -> list[float]:
    """Standard RoPE frequencies for dimension pairs 0, 2, 4, ..."""
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE pairs")
    return [1.0 / (theta ** (i / head_dim)) for i in range(0, head_dim, 2)]


def _ramp(ratio: float, beta_fast: float = BETA_FAST,
          beta_slow: float = BETA_SLOW) -> float:
    if ratio < beta_slow:
        return 0.0
    if ratio > beta_fast:
        return 1.0
    return (ratio - beta_slow) / (beta_fast - beta_slow)


def yarn_frequencies(head_dim: int, theta: float = 10000.0, scale: float = 1.0,
                     original_max_seq_len: int = 4096,
                     beta_fast: float = BETA_FAST,
                     beta_slow: float = BETA_SLOW) -> list[float]:
    """RoPE frequencies after YaRN NTK-by-parts scaling.

    scale = target_length / original_length (e.g. 32768/4096 = 8).
    scale <= 1 returns the plain RoPE frequencies unchanged.
    """
    freqs = base_frequencies(head_dim, theta)
    if scale <= 1.0:
        return freqs
    out = []
    for freq in freqs:
        wavelength = 2.0 * math.pi / freq
        ratio = original_max_seq_len / wavelength   # rotations per window
        gamma = _ramp(ratio, beta_fast, beta_slow)
        out.append((1.0 - gamma) * freq / scale + gamma * freq)
    return out


def yarn_attention_factor(scale: float) -> float:
    """Multiplier for attention logits (1/sqrt(d) * factor).

    YaRN temperature: t = 0.1 * ln(s) + 1; logits are scaled by
    sqrt(1/t) in the paper's parameterization of softmax temperature,
    equivalently sharpening attention as context grows. We expose the
    sharpening factor sqrt(t) applied to QK^T / sqrt(d_head); at
    s = 8 it is sqrt(0.1*ln 8 + 1) ~= 1.10.
    """
    if scale <= 1.0:
        return 1.0
    return math.sqrt(0.1 * math.log(scale) + 1.0)


def yarn_summary(head_dim: int = 64, theta: float = 10000.0, scale: float = 8.0,
                 original_max_seq_len: int = 4096) -> list[dict]:
    """Per-dimension-pair table for docs/examples: what changed and why."""
    rows = []
    base = base_frequencies(head_dim, theta)
    scaled = yarn_frequencies(head_dim, theta, scale, original_max_seq_len)
    for i, (b, s) in enumerate(zip(base, scaled)):
        wavelength = 2.0 * math.pi / b
        ratio = original_max_seq_len / wavelength
        gamma = _ramp(ratio) if scale > 1 else 1.0
        mode = ("extrapolate" if gamma == 1.0 else
                "interpolate" if gamma == 0.0 else "blend")
        rows.append({
            "pair": i, "dim": 2 * i, "base_freq": b, "yarn_freq": s,
            "wavelength": wavelength, "rotations_in_window": ratio,
            "gamma": gamma, "mode": mode,
        })
    return rows
