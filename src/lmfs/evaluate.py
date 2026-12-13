"""Evaluation: perplexity and simple exact-match checks.

Perplexity = exp(loss). Loss 2.4 -> PPL ~11: on average the model is as
surprised as if choosing among ~11 equally likely next tokens.
"""
from __future__ import annotations
import math

def perplexity(loss: float) -> float:
    return math.exp(loss)

def evaluate_loss(model, batches, device: str = "cpu") -> dict:
    import torch
    model.eval(); total, count = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            _, loss, _ = model(x.to(device), y.to(device))
            total += loss.item() * y.numel(); count += y.numel()
    mean = total / max(count, 1)
    return {"loss": mean, "perplexity": perplexity(mean), "tokens": count}

def exact_match(predictions: list[str], references: list[str]) -> float:
    if not references:
        return 0.0
    return sum(p.strip().lower() == r.strip().lower()
               for p, r in zip(predictions, references)) / len(references)
