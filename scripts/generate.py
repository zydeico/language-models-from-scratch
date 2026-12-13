#!/usr/bin/env python3
"""Generate text from a checkpoint."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from lmfs.config import ModelConfig
from lmfs.model import LanguageModel
from lmfs.tokenizer import BPETokenizer
from lmfs.train import load_checkpoint

def main():
    p = argparse.ArgumentParser(); p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--checkpoint", default="checkpoints/last.pt"); p.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p.add_argument("--max-new-tokens", type=int, default=50); p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()
    tok = BPETokenizer.load(a.tokenizer)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = LanguageModel(ModelConfig(**ckpt["model_config"])); load_checkpoint(a.checkpoint, model)
    ids = torch.tensor([tok.encode(a.prompt)], dtype=torch.long)
    print(tok.decode(model.generate(ids, max_new_tokens=a.max_new_tokens, temperature=a.temperature)[0].tolist()))
if __name__ == "__main__": main()
