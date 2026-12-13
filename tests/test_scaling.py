import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.config import (PRESETS, estimate_training, training_flops,
                         chinchilla_tokens, initial_loss)
from lmfs.dpo import dpo_loss_scalar
from lmfs.evaluate import perplexity

def test_initial_loss():
    assert abs(initial_loss(49152) - 10.8) < 0.05

def test_flops_and_chinchilla():
    assert training_flops(70e9, 15e12) == 6.3e24
    assert chinchilla_tokens(7e9) == 140e9

def test_70b_cost_estimate():
    est = estimate_training(70e9, 15e12, n_gpus=512, mfu=0.45, price_per_gpu_hour=2.50)
    assert 300 < est["days"] < 335          # ~317 days
    assert 9e6 < est["cost_usd"] < 10.5e6    # ~$9.7M

def test_presets_and_kv_cache():
    assert 300e6 < PRESETS["slm-350m"].num_params() < 400e6
    assert PRESETS["slm-350m"].kv_cache_bytes_per_token() == 24576

def test_dpo_and_perplexity():
    # chosen much better than rejected -> loss near 0; equal -> ln 2
    assert dpo_loss_scalar(-1, -5, -2, -2, beta=0.5) < 0.2
    assert abs(dpo_loss_scalar(-2, -2, -2, -2) - math.log(2)) < 1e-9
    assert abs(perplexity(2.4) - 11.02) < 0.1
