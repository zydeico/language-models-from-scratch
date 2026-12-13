#!/usr/bin/env python3
"""Train the BPE tokenizer on a text/JSONL corpus. Author: Daniel Vázquez."""
import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.tokenizer import BPETokenizer
from lmfs.data import load_jsonl

def main():
    p = argparse.ArgumentParser(); p.add_argument("--input", default="data/sample/train.jsonl")
    p.add_argument("--vocab-size", type=int, default=512); p.add_argument("--out", default="checkpoints/tokenizer.json")
    a = p.parse_args()
    text = "\n".join(r["text"] for r in load_jsonl(a.input)) if a.input.endswith(".jsonl") else open(a.input).read()
    tok = BPETokenizer().train(text, vocab_size=a.vocab_size)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); tok.save(a.out)
    print(f"vocab={len(tok)} saved={a.out} sample_ids={tok.encode('the model learns')[:10]}")
if __name__ == "__main__": main()
