"""Direct Preference Optimization (Rafailov et al. 2023).

Intuition: show the model two answers, one preferred. DPO increases the
preferred answer's probability relative to a frozen reference model,
without training a separate reward model (unlike RLHF/PPO).

    L = -log sigmoid( beta * [ (logp_w - logp_ref_w) - (logp_l - logp_ref_l) ] )
"""
from __future__ import annotations
import math

def dpo_loss_scalar(logp_chosen: float, logp_rejected: float,
                    ref_chosen: float, ref_rejected: float, beta: float = 0.1) -> float:
    """Pure-python DPO loss for one pair (unit-testable without torch)."""
    margin = beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))
    return -math.log(1.0 / (1.0 + math.exp(-margin)))

def dpo_loss(logp_chosen, logp_rejected, ref_chosen, ref_rejected, beta: float = 0.1):
    """Torch version over a batch; returns (loss, implicit-reward margin)."""
    import torch.nn.functional as F
    logits = beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))
    return -F.logsigmoid(logits).mean(), logits.detach().mean()

def sequence_logprob(model, input_ids, labels):
    """Sum of log-probs over unmasked label positions."""
    import torch, torch.nn.functional as F
    logits, _, _ = model(input_ids)
    logp = F.log_softmax(logits[:, :-1], dim=-1)
    targets = labels[:, 1:]
    mask = targets != -100
    gathered = logp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (gathered * mask).sum(dim=1)
