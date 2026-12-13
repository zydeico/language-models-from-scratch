#!/usr/bin/env python3
"""Dedup + pack JSONL into fixed-length token blocks (saved as JSON)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.data import load_jsonl, dedup_exact, pack_sequences
from lmfs.tokenizer import BPETokenizer

def main():
    p = argparse.ArgumentParser(); p.add_argument("--input", default="data/sample/train.jsonl")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p.add_argument("--seq-len", type=int, default=128); p.add_argument("--out", default="data/processed/blocks.json")
    a = p.parse_args()
    rows = dedup_exact(load_jsonl(a.input)); tok = BPETokenizer.load(a.tokenizer)
    blocks = pack_sequences([tok.encode(r["text"]) for r in rows], a.seq_len, tok.vocab["<|endoftext|>"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(blocks, open(a.out, "w"))
    print(f"documents={len(rows)} blocks={len(blocks)} seq_len={a.seq_len} tokens={len(blocks)*a.seq_len}")
if __name__ == "__main__": main()
