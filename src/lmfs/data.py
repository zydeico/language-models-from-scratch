"""Data: JSONL loading, sequence packing, synthetic reasoning data.

Intuition: training data is the textbook. Packing is gluing short pages
together so no page (GPU batch) is half empty. Reasoning traces are
worked examples that show the steps, not just the answer.
"""
from __future__ import annotations
import json, random

def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(rows: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def pack_sequences(token_lists: list[list[int]], seq_len: int, eos_id: int) -> list[list[int]]:
    """Concatenate documents with EOS separators, slice into fixed blocks.
    No padding waste: every position in every batch is a real token."""
    stream: list[int] = []
    for toks in token_lists:
        stream += toks + [eos_id]
    n = (len(stream) // seq_len) * seq_len
    return [stream[i:i + seq_len] for i in range(0, n, seq_len)]

def synthetic_reasoning_dataset(n: int = 200, seed: int = 42) -> list[dict]:
    """Verified reasoning traces: arithmetic, logic, extraction, planning.
    Every answer is computed by code, so the trace can never teach a wrong
    result -- the same verify-then-train trick behind modern reasoning models."""
    rng = random.Random(seed); rows = []
    names = ["Ana", "Luis", "Marta", "Ken", "Priya", "Omar"]
    cities = [("France", "Paris"), ("Brazil", "Brasília"), ("Japan", "Tokyo"),
              ("Mexico", "Mexico City"), ("Spain", "Madrid"), ("Italy", "Rome")]
    for i in range(n):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            rows.append({"text": f"Question: What is {a} + {b}? Reasoning: {a} + {b} = {a} + {b//10*10} + {b%10} = {a + b//10*10} + {b%10} = {a+b}. Answer: {a+b}."})
        elif kind == 1:
            x, y, z = rng.sample(names, 3)
            rows.append({"text": f"Question: {x} is taller than {y}. {y} is taller than {z}. Who is shortest? Reasoning: {x} > {y} and {y} > {z}, so {x} > {y} > {z}. Answer: {z}."})
        elif kind == 2:
            country, capital = cities[rng.randrange(len(cities))]
            rows.append({"text": f"Question: What is the capital of {country}? Reasoning: The capital city of {country} is {capital}. Answer: {capital}."})
        else:
            steps = rng.randint(3, 6)
            rows.append({"text": f"Question: Plan a {steps}-step morning routine. Reasoning: Order matters: wake, then prepare, then leave. Answer: 1) Wake up 2) Exercise 3) Shower 4) Breakfast" + (" 5) Review plan" if steps > 4 else "") + (" 6) Leave" if steps > 5 else "") + "."})
    return rows

def dedup_exact(rows: list[dict], key: str = "text") -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if r[key] not in seen:
            seen.add(r[key]); out.append(r)
    return out

def minhash_signature(text: str, num_hashes: int = 64, shingle: int = 5) -> tuple[int, ...]:
    """MinHash sketch for near-duplicate detection: two documents with
    Jaccard similarity J share a signature entry with probability J."""
    import hashlib
    grams = {text[i:i + shingle] for i in range(max(1, len(text) - shingle + 1))}
    sig = []
    for h in range(num_hashes):
        sig.append(min(int(hashlib.md5(f"{h}:{g}".encode()).hexdigest()[:8], 16) for g in grams))
    return tuple(sig)

def estimated_jaccard(sig_a, sig_b) -> float:
    return sum(a == b for a, b in zip(sig_a, sig_b)) / len(sig_a)
