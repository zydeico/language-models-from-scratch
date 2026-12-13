#!/usr/bin/env python3
"""Train the SLM preset (or tiny CPU preset with --preset tiny)."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from lmfs.config import PRESETS, TrainConfig
from lmfs.data import load_jsonl, pack_sequences
from lmfs.model import LanguageModel
from lmfs.tokenizer import BPETokenizer
from lmfs.train import train, batches_from_blocks

def main():
    p = argparse.ArgumentParser(); p.add_argument("--preset", default="tiny", choices=list(PRESETS))
    p.add_argument("--data", default="data/sample/train.jsonl"); p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seq-len", type=int, default=128); p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    rows = load_jsonl(a.data); text = "\n".join(r["text"] for r in rows)
    cfg = PRESETS[a.preset]
    tok = BPETokenizer().train(text, vocab_size=min(cfg.vocab_size, 1024))
    cfg = type(cfg)(**{**cfg.__dict__, "vocab_size": len(tok)})
    os.makedirs("checkpoints", exist_ok=True); tok.save("checkpoints/tokenizer.json")
    blocks = pack_sequences([tok.encode(r["text"]) for r in rows], a.seq_len, tok.vocab["<|endoftext|>"])
    print(f"preset={a.preset} params={cfg.num_params()/1e6:.1f}M vocab={len(tok)} blocks={len(blocks)}")
    model = LanguageModel(cfg)
    train(model, list(batches_from_blocks(blocks, a.batch_size)),
          TrainConfig(max_steps=a.steps, warmup_steps=20, seq_len=a.seq_len, batch_size=a.batch_size))
    ids = torch.tensor([tok.encode("Question: What is 2 + 2?")], dtype=torch.long)
    print("sample:", tok.decode(model.generate(ids, max_new_tokens=30, temperature=0.7)[0].tolist()))
if __name__ == "__main__": main()
