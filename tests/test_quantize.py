import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.quantize import size_table, fake_quantize, model_size_mb

def test_350m_sizes():
    t = size_table(350e6)
    assert abs(t["bf16_mb"] - 700) < 1 and abs(t["int8_mb"] - 350) < 1
    assert 190 < t["int4_mb"] < 210

def test_fake_quantize_bounded_error():
    values = [0.1, -0.5, 1.0, 0.333]
    out = fake_quantize(values, bits=8)
    assert all(abs(a - b) < 0.01 for a, b in zip(values, out))
    assert model_size_mb(7e9, 16) == 14000
