"""Weight-only quantization math and fake-quant simulation.

Intuition: storing a weight in 4 bits instead of 16 is writing a number
with fewer decimal places. 3.14159 -> 3.14 loses a little, saves a lot.
A 350M model: bf16 ~700MB, INT8 ~350MB, INT4 ~200MB (with scales).
"""
from __future__ import annotations

def model_size_mb(num_params: float, bits: int) -> float:
    return num_params * bits / 8 / 1e6

def size_table(num_params: float) -> dict:
    return {"bf16_mb": model_size_mb(num_params, 16),
            "int8_mb": model_size_mb(num_params, 8),
            "int4_mb": model_size_mb(num_params, 4) * 1.14}  # +scales/zero-points

def fake_quantize(values: list[float], bits: int = 8) -> list[float]:
    """Symmetric per-tensor fake quantization (pure python, testable)."""
    if not values:
        return []
    levels = 2 ** (bits - 1) - 1
    scale = max(abs(v) for v in values) / levels or 1.0
    return [round(max(-levels, min(levels, round(v / scale))) * scale, 10) for v in values]

def quantize_torch(model, bits: int = 8):
    """In-place fake-quant of every Linear weight (simulates INT8/INT4 error)."""
    import torch, torch.nn as nn
    levels = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                w = m.weight.data
                scale = w.abs().amax() / levels
                if scale > 0:
                    m.weight.data = torch.clamp(torch.round(w / scale), -levels, levels) * scale
    return model
