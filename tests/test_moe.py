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

def test_moe_forward_shape_and_aux():
    if _skip(): return
    from lmfs.moe import MixtureOfExperts
    moe = MixtureOfExperts(d_model=32, d_ff=64, num_experts=4, top_k=2)
    x = torch.randn(2, 16, 32)
    y, aux = moe(x)
    assert y.shape == x.shape
    assert aux.item() >= 1.0 - 1e-5          # E*sum(f_i P_i) >= 1
    assert moe.capacity(32) == 20             # ceil(1.25*32*2/4)

def test_moe_capacity_dropping_and_padding():
    if _skip(): return
    from lmfs.moe import MixtureOfExperts
    moe = MixtureOfExperts(d_model=16, d_ff=32, num_experts=2, top_k=1,
                           capacity_factor=0.5)
    x = torch.randn(1, 64, 16)
    y, _ = moe(x)
    assert y.shape == x.shape
    assert moe.last_dropped > 0               # capacity 16/expert < 64 tokens
    mask = torch.ones(1, 64, dtype=torch.bool); mask[:, 32:] = False
    y2, _ = moe(x, mask=mask)
    assert bool((y2[:, 32:] == 0).all())     # padding never routed

def test_moe_model_integration_and_params():
    if _skip(): return
    from lmfs.config import ModelConfig
    from lmfs.model import LanguageModel
    dense = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4,
                        n_kv_heads=2, max_seq_len=64)
    sparse = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4,
                         n_kv_heads=2, max_seq_len=64, use_moe=True,
                         num_experts=4, moe_top_k=2)
    assert sparse.num_params() > dense.num_params()
    assert sparse.active_params() < sparse.num_params()
    model = LanguageModel(sparse)
    idx = torch.randint(0, 128, (2, 12))
    logits, loss, _ = model(idx, idx)
    assert logits.shape == (2, 12, 128) and loss.item() > 0
    assert model.last_aux_loss is not None
    loss.backward()                           # router gets gradients
    grad = model.layers[0].mlp.router.weight.grad
    assert grad is not None and grad.abs().sum() > 0
