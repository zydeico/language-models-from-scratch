import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.yarn import (base_frequencies, yarn_attention_factor,
                       yarn_frequencies, yarn_summary)

def test_scale_one_is_plain_rope():
    assert yarn_frequencies(64, 10000.0, scale=1.0) == base_frequencies(64, 10000.0)
    assert yarn_attention_factor(1.0) == 1.0

def test_yarn_4k_to_32k_by_parts():
    base = base_frequencies(64, 10000.0)
    scaled = yarn_frequencies(64, 10000.0, scale=8.0, original_max_seq_len=4096)
    # Highest-frequency pair extrapolates: unchanged.
    assert scaled[0] == base[0]
    # Lowest-frequency pair interpolates: divided by the scale.
    assert abs(scaled[-1] - base[-1] / 8.0) < 1e-12
    # Every scaled frequency lies between base/8 and base.
    for b, s in zip(base, scaled):
        assert b / 8.0 - 1e-12 <= s <= b + 1e-12
    # Attention sharpening at s=8: sqrt(0.1 ln 8 + 1) ~= 1.10
    assert abs(yarn_attention_factor(8.0) - math.sqrt(0.1 * math.log(8) + 1)) < 1e-12

def test_yarn_summary_modes():
    rows = yarn_summary(head_dim=64, scale=8.0, original_max_seq_len=4096)
    modes = [r["mode"] for r in rows]
    assert modes[0] == "extrapolate" and modes[-1] == "interpolate"
    assert "blend" in modes
