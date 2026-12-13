import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.tokenizer import BPETokenizer

def trained():
    return BPETokenizer().train("the model learns the tokens. the tokens teach the model. " * 30, vocab_size=200)

def test_roundtrip():
    tok = trained()
    assert tok.decode(tok.encode("the model learns")) == "the model learns"

def test_merges_learn_frequent_chunks():
    tok = trained()
    assert len(tok.merges) > 0 and len(tok) <= 200

def test_save_load(tmp_path=None):
    import tempfile
    tok = trained()
    path = os.path.join(tempfile.mkdtemp(), "tok.json"); tok.save(path)
    assert BPETokenizer.load(path).encode("the model") == tok.encode("the model")
