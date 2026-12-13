# 07 · The LLM guide: 7B, 70B, MoE, distributed training

*Companion to [Building a Large Language Model](https://www.jdanvz.com/blog/building-a-large-language-model).*

## The intuition

An LLM is the same recipe with the volume turned up until physics
objects: the model no longer fits on one GPU, so the work — and the
memory — must be split across hundreds of machines that constantly
talk to each other. Most of LLM engineering is that splitting.

## Sizes and cost ledger

| Model | Tokens | FLOPs (6ND) | bf16 weights | INT4 | Train cost* |
|---|---|---|---|---|---|
| 350M | 20B | 4.2e19 | ~700 MB | ~200 MB | ~$1–3k |
| 7B | 2T | 8.4e22 | ~14 GB | ~4 GB | ~$130k |
| 70B | 15T | 6.3e24 | ~140 GB | ~40 GB | ~$9.7M |

\*512 H100-class GPUs, 45% MFU, $2.50/GPU-hour for the 70B row
(≈317 days); smaller rows scale linearly. Reproduce with
`scripts/train_llm.py`.

## Why one GPU is not enough

Training state is 16 bytes/parameter (bf16 weights+grads, fp32 master,
Adam moments): 70B → **1.12 TB**. An H100 has 80 GB. Hence parallelism:

- **Data parallel + ZeRO/FSDP**: shard optimizer/grads/weights across
  GPUs; all-reduce gradients each step. Communication per step ≈
  $2 \times \frac{n-1}{n} \times$ gradient bytes (ring all-reduce).
- **Tensor parallel (TP)**: split each matrix across GPUs in a node
  (NVLink); two all-reduces per layer per micro-batch.
- **Pipeline parallel (PP)**: different layers on different GPUs;
  micro-batches hide the bubble.
- **Expert parallel (EP)**: for MoE, experts live on different GPUs;
  tokens are routed all-to-all.

Typical 70B layout: TP=8 (inside node) × PP=8 × DP=8 = 512 GPUs.

## Mixture of experts (MoE)

Replace each MLP with $E$ experts and a router that sends each token to
top-$k$ experts. Parameters grow (capacity) while per-token compute
stays ~constant. Load-balancing loss keeps the router from collapsing
onto one expert:

$$\mathcal{L}_{bal} = E \sum_i f_i P_i$$

($f_i$ = fraction of tokens routed to expert $i$, $P_i$ = mean router
probability.) DeepSeek-class models pair fine-grained experts with a
shared expert and auxiliary-loss-free balancing.

## Stability at scale

Loss spikes are normal; divergence is not. Monitor grad norm, update
RMS, and per-layer activations; keep LR warmup long, clip at 1.0, use
bf16 (not fp16) to avoid overflow, and checkpoint often enough that
rolling back 500 steps is cheap.

## Long context

RoPE base frequency scaling (NTK/YaRN) + continued training on long
documents stretches 8k → 128k+. Attention cost $O(T^2)$ and KV cache
(24,576 B/token at 350M; ~320 KB/token at 70B) become the serving bill.

## MoE implementation in this repo

MoE is implemented, not just documented: `src/lmfs/moe.py` (router
top-k, SwiGLU experts, Switch load-balancing loss, capacity factor
with token dropping, padding-mask handling), integrated behind
`ModelConfig(use_moe=True, num_experts=8, moe_top_k=2)`. Full
walkthrough, math, and expected output: [13-moe.md](13-moe.md).
Try it: `python3 examples/moe_demo.py`. Long context (YaRN) and
FlashAttention/SDPA notes: [14-flash-attention-yarn.md](14-flash-attention-yarn.md).

## Code reference

`scripts/train_llm.py` (dry-run estimator; cluster launch documented,
never faked), `src/lmfs/config.py:estimate_training`,
`src/lmfs/moe.py`, `examples/moe_demo.py`.
