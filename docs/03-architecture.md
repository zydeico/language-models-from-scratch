# 03 · Architecture: attention algebra, RoPE, RMSNorm, SwiGLU, GQA

## The intuition

Each layer is a reading club. **Attention** lets every word look back at
earlier words and decide which matter ("it" → "the cat"). The **MLP**
then thinks privately about what was gathered. Repeat 24 times (SLM) or
80 times (70B LLM) and next-token prediction gets very good.

## Attention, with the algebra

$$Q = XW_q,\quad K = XW_k,\quad V = XW_v$$
$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_{head}}} + M\right)V$$

- $M$ is the causal mask ($-\infty$ above the diagonal): no peeking at
  the future. Without it, training loss collapses to ~0 and the model
  learns nothing.
- The $1/\sqrt{d_{head}}$ scaling: dot products of $d$-dim vectors grow
  like $\sqrt{d}$; unscaled, softmax saturates to one-hot and gradients
  vanish.
- Cost is $O(T^2 d)$ per layer — the reason long context is expensive
  and FlashAttention (tiling, never materializing $T \times T$) matters.

## RoPE: position as rotation

Rotary position embeddings rotate pairs of Q/K dimensions by an angle
proportional to position. The dot product $q_m \cdot k_n$ then depends
only on the relative distance $m-n$ — the model learns "three words
ago", not "position 417". No learned position table, better length
extrapolation. Implemented in `rope_tables` / `apply_rope` in
`src/lmfs/model.py`.

## RMSNorm

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2)+\epsilon}} \odot g$$

LayerNorm without mean-centering or bias: cheaper, equally effective,
used by LLaMA/DeepSeek-class models. Pre-norm placement (norm before
each sub-layer) keeps the residual stream clean.

## SwiGLU MLP

$$\text{MLP}(x) = W_{down}\big(\text{SiLU}(W_{gate}x) \odot W_{up}x\big)$$

Three matrices instead of two, so the hidden size is $\frac{8}{3}d$
(rounded to a multiple of 64) to keep the parameter count equal to a
classic $4d$ GELU MLP. The gate is a learned dimmer switch per neuron.

## GQA and the KV cache

Grouped-query attention: 16 query heads share 4 key/value heads. During
generation we cache K and V for every past token so each new token costs
one position of compute, not a re-read of the whole prompt.

KV cache per token (350M preset, bf16):

$$2\;(K,V) \times 24\;\text{layers} \times 4\;\text{kv heads} \times 64\;d_{head} \times 2\;\text{bytes} = 24{,}576\;\text{bytes/token}$$

A 4,096-token context therefore holds ~100 MB of KV cache — versus
~400 MB with full multi-head attention. GQA is a 4× serving discount.

## Parameter accounting (350M preset, exact)

| Component | Count |
|---|---|
| Embeddings 49,152 × 1,024 (tied head) | 50.3M |
| Per layer: attention | 1.57M |
| Per layer: SwiGLU MLP | 8.39M |
| 24 layers + norms | 239M + ε |
| **Total (preset, exact)** | **~316M** ("350M class") |

Verify: `python3 -c "from lmfs.config import SLM_350M; print(SLM_350M.num_params())"`.

## Expected output

Forward pass on the tiny preset: logits `(2, 16, 512)`, initial loss
≈ $\ln(512) \approx 6.2$, one KV cache per layer. See
`tests/test_model.py`.
