# 13 · Mixture of Experts: sparse capacity

*Author: Daniel Vázquez · [jdanvz.com](https://www.jdanvz.com)*

## The intuition

A dense MLP is one generalist who must handle every token — code,
poetry, arithmetic, Spanish. MoE hires $E$ specialists (experts) and a
receptionist (the router). Each token visits only its top-$k$
specialists. Total parameters (knowledge) grow with $E$; per-token
compute stays almost flat. That is how Mixtral 8×7B holds ~47B
parameters but spends like a ~13B dense model per token, and how
DeepSeek-class models scale capacity without scaling the serving bill
proportionally.

## The math

For token representation $x$:

$$g = xW_r, \qquad p = \mathrm{softmax}(g), \qquad
S(x) = \mathrm{argtopk}(p, k)$$

$$y = \sum_{i \in S(x)} \mathrm{gate}_i \cdot \mathrm{Expert}_i(x),
\qquad \mathrm{gate}_i = \frac{p_i}{\sum_{j \in S(x)} p_j}$$

Each expert is the same SwiGLU MLP as the dense model
(`down(silu(gate(x)) * up(x))`, [03-architecture.md](03-architecture.md)).

**Load balancing.** Left alone, the router collapses: one expert gets
slightly better, receives more tokens, gets better still, and the rest
starve. The Switch Transformer auxiliary loss punishes imbalance:

$$\mathcal{L}_{bal} = E \sum_i f_i P_i$$

$f_i$ = fraction of token–expert assignments sent to expert $i$,
$P_i$ = mean router probability for expert $i$. Uniform routing gives
$\mathcal{L}_{bal} = 1$; total collapse gives $\approx E$. Training
adds `moe_aux_loss_coef * L_bal` (default 0.01) to the language-model
loss. DeepSeek later showed auxiliary-loss-free balancing (bias terms
adjusted by load), but the aux loss is the clearest version to learn.

**Capacity.** Each expert accepts at most

$$\text{capacity} = \left\lceil \text{capacity\_factor} \cdot
\frac{\text{tokens} \cdot k}{E} \right\rceil$$

assignments per forward pass. Overflow assignments are dropped (that
expert contributes zero for that token; the residual stream still
carries it). `capacity_factor=1.25` is the standard training
compromise between wasted padding compute and dropped tokens; raise
it at inference if dropping hurts quality.

## Implementation walkthrough (`src/lmfs/moe.py`)

- `Expert` — one SwiGLU MLP.
- `MixtureOfExperts(d_model, d_ff, num_experts=8, top_k=2,
  capacity_factor=1.25)` — router `nn.Linear(d_model, E)`, expert
  `ModuleList`, forward returns `(y, aux_loss)`.
- Dispatch loop: for each expert, find its `(token, slot)` assignments,
  keep the highest-gate ones up to capacity, run the expert on just
  those tokens, scatter-add gate-weighted outputs back. Padding
  tokens (`mask=False`) are never routed and return zero.
- `last_aux_loss` / `last_dropped` expose routing health per forward.

Integration is one config flag — the dense path is untouched:

```python
from lmfs.config import ModelConfig
from lmfs.model import LanguageModel

cfg = ModelConfig(vocab_size=49152, d_model=1024, n_layers=24,
                  n_heads=16, n_kv_heads=4, max_seq_len=4096,
                  use_moe=True, num_experts=8, moe_top_k=2,
                  moe_capacity_factor=1.25, moe_aux_loss_coef=0.01)
model = LanguageModel(cfg)
print(cfg.num_params(), cfg.active_params())   # total vs per-token
logits, loss, _ = model(idx, targets)          # loss includes aux term
print(model.last_aux_loss)                     # ~1.0 when balanced
```

## Run it

```bash
python3 examples/moe_demo.py
```

Expected output (numbers vary slightly by seed/version):

```text
input (2, 32, 64) -> output (2, 32, 64)
capacity per expert: 20 assignments (64 tokens x top-2 / 8 experts x 1.25)
load-balancing aux loss: 1.0xx (1.000 = perfectly uniform routing)
dropped assignments: 0
padding rows are zero: True
dense params:  0.75M (active 0.75M)
MoE params:    4.20M (active 1.25M per token)
MoE forward: logits (2, 16, 512), loss x.xxx (includes 0.01 x aux 1.0xx)
```

## Engineering notes

- **Expert parallel (EP)**: at scale, experts live on different GPUs
  and tokens travel all-to-all ([07-llm-guide.md](07-llm-guide.md)).
  This repo's single-device dispatch teaches the semantics; EP is a
  transport optimization of the same math.
- **Fine-grained + shared experts** (DeepSeek): many small experts
  plus one always-on shared expert improves specialization. The
  config here can emulate the shape (`num_experts=64, moe_top_k=8`
  with smaller `d_ff`); a shared expert is a one-line addition to the
  dispatch loop.
- **Watch the aux loss**: if it climbs toward $E$, the router is
  collapsing — raise `moe_aux_loss_coef` or add router z-loss.
- **Memory**: all experts' weights must fit (or be sharded) even
  though only top-$k$ compute per token. MoE trades memory for
  compute; serving bills follow active params, RAM follows total.
