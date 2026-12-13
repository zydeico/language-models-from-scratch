import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.data import (load_jsonl, pack_sequences, synthetic_reasoning_dataset,
                       dedup_exact, minhash_signature, estimated_jaccard)
ROOT = os.path.join(os.path.dirname(__file__), "..")

def test_sample_data_counts():
    assert len(load_jsonl(f"{ROOT}/data/sample/train.jsonl")) >= 50
    assert len(load_jsonl(f"{ROOT}/data/sample/sft.jsonl")) == 20
    assert len(load_jsonl(f"{ROOT}/data/sample/dpo.jsonl")) == 10

def test_packing_no_padding():
    blocks = pack_sequences([[1, 2, 3]] * 10, seq_len=8, eos_id=0)
    assert all(len(b) == 8 for b in blocks) and len(blocks) == 5

def test_reasoning_answers_verified():
    for row in synthetic_reasoning_dataset(40):
        assert "Reasoning:" in row["text"] and "Answer:" in row["text"]

def test_dedup_and_minhash():
    assert len(dedup_exact([{"text": "a"}, {"text": "a"}, {"text": "b"}])) == 2
    sig = minhash_signature("the quick brown fox jumps over the lazy dog")
    assert estimated_jaccard(sig, sig) == 1.0
