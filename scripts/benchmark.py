#!/usr/bin/env python3
"""Throughput benchmark: tokens/sec for prefill + decode on this machine."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from lmfs.config import PRESETS
from lmfs.model import LanguageModel

def main():
    p = argparse.ArgumentParser(); p.add_argument("--preset", default="tiny", choices=list(PRESETS))
    p.add_argument("--prompt-len", type=int, default=64); p.add_argument("--new-tokens", type=int, default=64)
    a = p.parse_args()
    cfg = PRESETS[a.preset]; model = LanguageModel(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, a.prompt_len))
    t0 = time.time(); model.generate(ids, max_new_tokens=a.new_tokens, temperature=0.8); dt = time.time() - t0
    print(f"preset={a.preset} params={cfg.num_params()/1e6:.1f}M decode={a.new_tokens/dt:.1f} tok/s elapsed={dt:.2f}s")
if __name__ == "__main__": main()
