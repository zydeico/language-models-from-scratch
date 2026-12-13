"""Supervised fine-tuning: chat template, loss on assistant tokens only.

Intuition: pretraining teaches language; SFT teaches manners. We only
grade the assistant's words (mask = -100 elsewhere), never the question.
"""
from __future__ import annotations

CHAT_TEMPLATE = "<|system|>{system}<|endoftext|><|user|>{user}<|endoftext|><|assistant|>{assistant}<|endoftext|>"

def format_chat(system: str, user: str, assistant: str = "") -> str:
    return CHAT_TEMPLATE.format(system=system, user=user, assistant=assistant)

def encode_sft_example(tokenizer, system: str, user: str, assistant: str):
    """Return (input_ids, labels); labels are -100 except assistant span."""
    prompt = format_chat(system, user, "")
    full = format_chat(system, user, assistant)
    prompt_ids, full_ids = tokenizer.encode(prompt), tokenizer.encode(full)
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels[:len(full_ids)]
