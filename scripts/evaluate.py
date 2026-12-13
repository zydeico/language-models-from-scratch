#!/usr/bin/env python3
"""Evaluate a checkpoint: loss + perplexity on JSONL text."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from lmfs.config import ModelConfig
from lmfs.data import load_jsonl, pack_sequences
from lmfs.evaluate import evaluate_loss
from lmfs.model import LanguageModel
from lmfs.tokenizer import BPETokenizer
from lmfs.train import load_checkpoint, batches_from_blocks

def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", default="checkpoints/last.pt")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p.add_argument("--data", default="data/sample/train.jsonl"); p.add_argument("--seq-len", type=int, default=128)
    a = p.parse_args()
    tok = BPETokenizer.load(a.tokenizer)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = LanguageModel(ModelConfig(**ckpt["model_config"])); load_checkpoint(a.checkpoint, model)
    rows = load_jsonl(a.data)
    blocks = pack_sequences([tok.encode(r["text"]) for r in rows], a.seq_len, tok.vocab["<|endoftext|>"])
    print(evaluate_loss(model, list(batches_from_blocks(blocks, 8))))
if __name__ == "__main__": main()
