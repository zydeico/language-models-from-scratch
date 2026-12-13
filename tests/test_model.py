import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
try:
    import torch
except ImportError:
    torch = None

def _skip():
    if torch is None:
        try:
            import pytest; pytest.skip("torch not installed")
        except ImportError:
            return True
    return False

def test_forward_and_loss():
    if _skip(): return
    from lmfs.config import TINY
    from lmfs.model import LanguageModel
    model = LanguageModel(TINY)
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    logits, loss, caches = model(x, x)
    assert logits.shape == (2, 16, TINY.vocab_size) and loss.item() > 0
    assert len(caches) == TINY.n_layers

def test_generate_with_kv_cache():
    if _skip(): return
    from lmfs.config import TINY
    from lmfs.model import LanguageModel
    model = LanguageModel(TINY)
    out = model.generate(torch.randint(0, TINY.vocab_size, (1, 4)), max_new_tokens=10)
    assert out.shape == (1, 14)

def test_training_step_reduces_loss():
    if _skip(): return
    from lmfs.config import TINY, TrainConfig
    from lmfs.model import LanguageModel
    from lmfs.train import train
    torch.manual_seed(0)
    batch = torch.randint(0, TINY.vocab_size, (4, 32))
    batches = [(batch[:, :-1], batch[:, 1:])]
    history = train(LanguageModel(TINY), batches,
                    TrainConfig(max_steps=30, warmup_steps=5, log_every=10,
                                checkpoint_dir="/tmp/lmfs-test-ckpt"))
    assert history[-1]["loss"] < history[0]["loss"]
