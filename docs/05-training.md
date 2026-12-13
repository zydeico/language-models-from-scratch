# 05 · Training: loss, AdamW, schedules, scaling laws

## The intuition

Training is a student doing millions of flash-card reps: guess the next
token, see the answer, nudge every dial a tiny bit toward guessing
better. Warmup = easy reps first. Learning-rate decay = settling down
instead of bouncing around the answer forever.

## The loss

$$\mathcal{L} = -\frac{1}{T}\sum_t \log P_\theta(x_t \mid x_{<t})$$

Starts at $\ln(49152) \approx 10.8$ (uniform guessing). Healthy 350M
trajectory: **10.8 → 4.5 → 2.9 → 2.4**, validation perplexity
$e^{2.4} \approx 11$. A loss that plateaus early usually means data,
LR, or masking bugs — in that order.

## AdamW

Adam keeps running averages of gradients ($m$) and squared gradients
($v$), with bias correction, and AdamW decouples weight decay from the
adaptive step:

$$\theta \leftarrow \theta - \eta\left(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\right)$$

Defaults here: $\beta = (0.9, 0.95)$, $\lambda = 0.1$ on matrices only
(no decay on norms/embeddings of dim < 2 — see `make_optimizer`).
Gradient clipping at global norm 1.0 prevents one bad batch from
detonating the run.

## Cosine schedule with warmup

Linear warmup (100–2,000 steps at scale), then cosine decay to 10% of
peak LR (`cosine_lr` in `src/lmfs/train.py`). Peak LR scales down with
model size: ~3e-4 for 350M, ~1.5e-4 for 7B, ~6e-5 for 70B (bf16,
large batches).

## Scaling laws: C ≈ 6ND

Training compute $C$ (FLOPs) for $N$ parameters on $D$ tokens:

$$C \approx 6ND \quad (\text{2N forward} + \text{4N backward, per token})$$

**Chinchilla** (Hoffmann et al. 2022): compute-optimal is ≈ **20 tokens
per parameter**. A 7B model wants ~140B tokens; a 350M model ~7B.
Modern small models deliberately *over-train* past Chinchilla (more
tokens, same size) because inference cost dominates lifetime cost.

### Worked example (the 70B ledger)

$N = 70\text{B}$, $D = 15\text{T}$ tokens:

$$C = 6 \times 70\times10^9 \times 15\times10^{12} = 6.3\times10^{24}\ \text{FLOPs}$$

On 512 H100s at 45% MFU (model FLOPs utilization):
≈ **317 days**, ≈ 3.9M GPU-hours, ≈ **$9.7M** at $2.50/GPU-hour.
Reproduce it: `python3 scripts/train_llm.py --preset llm-70b --tokens 15e12`.

## Precision and memory (training state)

Per parameter with AdamW in mixed precision: bf16 weights 2 B + bf16
grads 2 B + fp32 master weights 4 B + Adam $m,v$ 8 B = **16 bytes/param**.
A 70B model needs 1.12 TB of training state before activations — the
reason ZeRO/FSDP sharding exists ([07-llm-guide.md](07-llm-guide.md)).

## Checkpoints

`save_checkpoint` stores model + optimizer + step + configs; resume is
exact, not approximate. A 350M checkpoint with optimizer state is
~4–5 GB; weights-only bf16 is ~700 MB.

## Code reference

`src/lmfs/train.py`, `scripts/train_slm.py --preset tiny --steps 200`.
