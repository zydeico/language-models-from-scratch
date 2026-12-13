# 14 · FlashAttention and YaRN: fast attention, long context

*Author: Daniel Vázquez · [jdanvz.com](https://www.jdanvz.com)*

## FlashAttention: the intuition

Naive attention writes the whole $T \times T$ score matrix to GPU
memory, softmaxes it, multiplies by $V$, and reads it all back. At
$T = 32{,}768$ that matrix is a billion numbers — the memory traffic,
not the arithmetic, is the bottleneck. FlashAttention never
materializes it: it tiles $Q$, $K$, $V$ into blocks that fit in fast
on-chip SRAM, and maintains a running softmax with the **online
softmax** recurrence.

## Online softmax math

For a row of scores $s_1, \dots, s_T$, softmax needs the max $m$ and
the sum $\ell = \sum_j e^{s_j - m}$. Processing blocks $b = 1, 2, \dots$:

$$m_b = \max(m_{b-1}, \max s^{(b)}), \qquad
\ell_b = e^{m_{b-1} - m_b}\,\ell_{b-1} + \sum_j e^{s^{(b)}_j - m_b}$$

$$\text{out}_b = e^{m_{b-1} - m_b}\,\text{out}_{b-1}
+ \sum_j e^{s^{(b)}_j - m_b} v_j, \qquad
\text{out} = \text{out}_B / \ell_B$$

The rescaling factors $e^{m_{b-1}-m_b}$ keep everything numerically
stable while only ever holding one block in SRAM. Result: exact
attention (not an approximation), memory $O(T)$ instead of $O(T^2)$,
and typically 2–4× faster wall-clock because HBM traffic collapses.
FlashAttention-2/3 add better parallelism and warp scheduling; the
tiling + online-softmax core is the same.

| | Naive attention | FlashAttention |
|---|---|---|
| Score matrix in HBM | $T^2$ floats | never materialized |
| Memory | $O(T^2)$ | $O(T)$ |
| Exactness | exact | exact |
| Bottleneck | HBM bandwidth | closer to compute-bound |

## How this codebase uses it: SDPA

`src/lmfs/model.py` calls `F.scaled_dot_product_attention` (SDPA),
PyTorch's fused attention API. Backend selection is automatic:

- **CUDA + fp16/bf16 + supported head_dim** → FlashAttention kernel
  (or the memory-efficient xFormers-style kernel when FlashAttention's
  constraints — e.g. arbitrary attention bias — rule it out).
- **MPS (Apple Silicon)** → fused MPS attention kernel.
- **CPU** → math fallback (correct, materializes scores; fine for the
  tiny preset, painful at long $T$).

Caveats that silently disable the fast path: fp32 inputs on CUDA,
attention masks/biases with arbitrary shapes, dropout > 0 in some
versions, head_dim not divisible by 8. This repo passes `is_causal`
(no explicit mask) precisely so the fused kernels stay eligible.

Verify which backend you got:

```python
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

q = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
    out = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
print(out.shape)   # works => FlashAttention path available on this setup
```

If that raises, try `SDPBackend.EFFICIENT_ATTENTION`, then check dtype
(bf16/fp16), device, and head_dim. On CPU/MPS there is no
FlashAttention kernel; SDPA still gives you the best available fused
path, and the math is identical.

## YaRN: stretching RoPE from 4k to 32k

### The intuition

RoPE rotates dimension pairs at different speeds. Fast pairs encode
local order and already cycle many times inside 4k — at 32k their
angles are familiar. Slow pairs encode global position and rotate to
angles never seen in training — attention breaks. YaRN (NTK-by-parts)
slows down only the slow pairs:

- **High frequency** (wavelength short, many rotations per window):
  extrapolate — leave the frequency unchanged.
- **Low frequency** (less than one rotation per window): interpolate
  — divide the frequency by the scale $s = 32k/4k = 8$, mapping 32k
  positions back into the trained angle range.
- **Middle**: blend with a ramp $\gamma(r)$, $r = L / \lambda$
  rotations per window, $\beta_{slow} = 1$, $\beta_{fast} = 32$:

$$\gamma(r) = \begin{cases}
0 & r < \beta_{slow} \\
1 & r > \beta_{fast} \\
\frac{r - \beta_{slow}}{\beta_{fast} - \beta_{slow}} & \text{otherwise}
\end{cases}
\qquad
f' = (1-\gamma)\frac{f}{s} + \gamma f$$

YaRN also sharpens attention logits by $\sqrt{0.1\ln s + 1}$
($\approx 1.10$ at $s = 8$), counteracting attention-entropy growth
over longer sequences. Implementation: `src/lmfs/yarn.py` (pure math,
no torch), wired into `model.py` via config.

### Worked example: 4k → 32k

```bash
python3 examples/long_context_yarn.py
```

```text
Extending context 4096 -> 32768 (YaRN scale s=8)
Attention sharpening factor: 1.099

pair   wavelength rotations/4k  gamma  mode
   0          6.3       652.0   1.00  extrapolate
   ...
  15        ...           ...   0.xx  blend
   ...
  31       6283.0         0.65   0.00  interpolate
```

Enable it in the model (then fine-tune briefly on long documents —
YaRN makes long context *possible*, a little long-data training makes
it *good*):

```python
cfg = ModelConfig(..., max_seq_len=32768,
                  yarn_scale=8.0,                    # 32768 / 4096
                  yarn_original_max_seq_len=4096)    # what it trained at
model = LanguageModel(cfg)
```

Remember the serving bill grows with context: KV cache is
24,576 B/token at the 350M preset, so 32k context ≈ 800 MB per user
before batching ([10-serving.md](10-serving.md)). FlashAttention
fixes compute/memory of the score matrix; it does not shrink the KV
cache — GQA (already in this repo) is what keeps that manageable.
