"""Training loop: AdamW, cosine LR with warmup, grad clipping, checkpoints.

Intuition: training is a student doing millions of flash-card reps.
Warmup = easy reps first. Cosine decay = slowly lowering the learning
rate so the student settles instead of bouncing around the answer.
Loss starts at ln(vocab) ~ 10.8 for V=49,152 (pure guessing) and a
healthy 350M run falls roughly 10.8 -> 4.5 -> 2.9 -> 2.4.
"""
from __future__ import annotations
import math, os, time
import torch
from .config import ModelConfig, TrainConfig
from .model import LanguageModel

def cosine_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)

def make_optimizer(model, cfg: TrainConfig):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=cfg.betas)

def save_checkpoint(path, model, optimizer, step, model_cfg, train_cfg):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "model_config": model_cfg.__dict__,
                "train_config": train_cfg.__dict__}, path)

def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("step", 0)

def train(model: LanguageModel, batches, cfg: TrainConfig, device: str = "cpu",
          resume_from: str | None = None) -> list[dict]:
    """batches: iterable of (x, y) LongTensors, cycled until max_steps."""
    torch.manual_seed(cfg.seed)
    model.to(device).train()
    optimizer = make_optimizer(model, cfg)
    start = load_checkpoint(resume_from, model, optimizer) if resume_from else 0
    history, iterator, t0 = [], iter(batches), time.time()
    for step in range(start, cfg.max_steps):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(batches); x, y = next(iterator)
        lr = cosine_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        _, loss, _ = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
            row = {"step": step, "loss": round(loss.item(), 4), "lr": lr,
                   "grad_norm": round(float(grad_norm), 3),
                   "elapsed_s": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step:>6}  loss {row['loss']:.4f}  lr {lr:.2e}  |g| {row['grad_norm']:.2f}")
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    save_checkpoint(os.path.join(cfg.checkpoint_dir, "last.pt"), model, optimizer,
                    cfg.max_steps, model.cfg, cfg)
    return history

def batches_from_blocks(blocks: list[list[int]], batch_size: int):
    """Yield (x, y) where y is x shifted by one: predict the next token."""
    tensors = [torch.tensor(b, dtype=torch.long) for b in blocks]
    for i in range(0, len(tensors) - batch_size + 1, batch_size):
        batch = torch.stack(tensors[i:i + batch_size])
        yield batch[:, :-1], batch[:, 1:]
