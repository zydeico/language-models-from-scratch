# 01 · Foundations: what a language model actually is

*Author: Daniel Vázquez · Companion to [Building a Small Language Model From Scratch](https://www.jdanvz.com/blog/building-a-small-language-model-from-scratch)*

## The intuition (explain it to a child)

A language model is a very good guesser. Show it "The capital of France
is ___" and it guesses "Paris", because it has read that pattern many
times. It does not memorize a rule book; it adjusts billions of small
dials (parameters) until its guesses stop being wrong.

Everything in this repository serves one objective: **predict the next
token**. Chat, reasoning, code, translation — all of it is next-token
prediction, trained well and prompted well.

## Tokens, not words

Models read **tokens**: pieces of words produced by a tokenizer
([02-tokenization.md](02-tokenization.md)). "unbelievable" might be
`un + believ + able`. A vocabulary of 49,152 tokens covers English,
Spanish, code and numbers with an average of ~4 characters per token.

## Embeddings: words become coordinates

Each token id looks up a vector in an embedding table
$E \in \mathbb{R}^{V \times d}$:

$$x = E[\text{token}] \in \mathbb{R}^d$$

Similar tokens end up with similar vectors. The classic party trick
$\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$ is real
geometry learned from co-occurrence, not programmed knowledge.

## The probability model

A decoder-only transformer factorizes text autoregressively:

$$P(x_1,\dots,x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

Training minimizes cross-entropy against the true next token:

$$\mathcal{L} = -\frac{1}{T}\sum_t \log P_\theta(x_t \mid x_{<t})$$

A model that guesses uniformly over $V = 49{,}152$ tokens has loss
$\ln(49152) \approx 10.8$. That number is your first sanity check: if
step 0 does not print ≈10.8, something is wired wrong. A healthy 350M
run falls roughly 10.8 → 4.5 → 2.9 → 2.4 (perplexity $e^{2.4} \approx 11$).

## The residual stream

Think of each position carrying a notebook (the residual stream,
dimension $d$). Every layer reads the notebook, writes an update, and
passes it on:

$$x \leftarrow x + \text{Attention}(\text{RMSNorm}(x)), \qquad
  x \leftarrow x + \text{MLP}(\text{RMSNorm}(x))$$

Residual connections are why 80-layer networks train at all: gradients
always have a clean highway back to the embeddings.

## Code reference

- `src/lmfs/model.py` — the full transformer (~200 lines).
- `src/lmfs/config.py` — presets: `tiny` (CPU), `slm-350m`, `llm-7b`, `llm-70b`.
- `examples/quickstart.py` — train a tiny model in minutes.

## Expected output

```text
tiny model: 0.80M params, vocab 512, 12 blocks
step      0  loss 5.76  lr 1.50e-05  |g| 2.31
step    100  loss 2.87  lr 3.00e-04  |g| 0.94
step    199  loss 2.41  lr 3.10e-05  |g| 0.71
```

(Loss starts near $\ln(\text{vocab})$; sample corpus vocab is ~318, so ~5.8.)
