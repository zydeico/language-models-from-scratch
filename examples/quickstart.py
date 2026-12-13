#!/usr/bin/env python3
"""Train a tiny model on the sample data and generate. CPU, minutes, no downloads.
Author: Daniel Vázquez. Expected: loss falls from ~ln(vocab) toward <3."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
try:
    import torch
except ImportError:
    # Tokenizer-only demo path when torch is not installed.
    from lmfs.tokenizer import BPETokenizer
    from lmfs.data import load_jsonl
    rows = load_jsonl(os.path.join(os.path.dirname(__file__), "..", "data/sample/train.jsonl"))
    tok = BPETokenizer().train("\n".join(r["text"] for r in rows), vocab_size=512)
    ids = tok.encode("The capital of France is Paris")
    print("torch not installed -> tokenizer demo. vocab:", len(tok), "ids:", ids)
    print("roundtrip:", tok.decode(ids)); print("Install torch to train: pip install -r requirements.txt")
    raise SystemExit(0)
from lmfs.config import TINY, TrainConfig
from lmfs.data import load_jsonl, pack_sequences
from lmfs.model import LanguageModel
from lmfs.tokenizer import BPETokenizer
from lmfs.train import train, batches_from_blocks

root = os.path.join(os.path.dirname(__file__), "..")
rows = load_jsonl(os.path.join(root, "data/sample/train.jsonl"))
tok = BPETokenizer().train("\n".join(r["text"] for r in rows), vocab_size=512)
cfg = type(TINY)(**{**TINY.__dict__, "vocab_size": len(tok)})
os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
tok.save(os.path.join(root, "checkpoints/tokenizer.json"))
blocks = pack_sequences([tok.encode(r["text"]) for r in rows], 128, tok.vocab["<|endoftext|>"])
print(f"tiny model: {cfg.num_params()/1e6:.2f}M params, vocab {len(tok)}, {len(blocks)} blocks")
model = LanguageModel(cfg)
train(model, list(batches_from_blocks(blocks, 8)),
      TrainConfig(max_steps=200, warmup_steps=20, checkpoint_dir=os.path.join(root, "checkpoints")))
for prompt in ["The capital of France is", "Question: What is 2 + 2?"]:
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    print(prompt, "->", tok.decode(model.generate(ids, max_new_tokens=30, temperature=0.7)[0].tolist()))
