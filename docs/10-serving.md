# 10 · Serving: prefill/decode, batching, speculative decoding, quantization

## The intuition

Serving has two phases. **Prefill** reads your prompt (parallel, compute-
bound). **Decode** writes the answer one token at a time (serial,
memory-bandwidth-bound: every token re-reads all weights). A 350M bf16
model moves 700 MB per token; at 2 TB/s memory bandwidth that is a
~2,800 tok/s ceiling before batching — batching is how you share the
weight reads across users.

## KV cache and paged attention

Cache K/V per token (350M: 24,576 B/token; 4k context ≈ 100 MB/user).
PagedAttention (vLLM) stores the cache in fixed blocks like OS virtual
memory, eliminating fragmentation and enabling prefix sharing.

## Continuous batching

Static batching waits for the longest sequence; continuous batching
admits new requests as slots free, every decode step. This single
change is worth 2–10× throughput in production.

## Speculative decoding

A small draft model proposes $k$ tokens; the big model verifies them in
one parallel pass, accepting each with probability
$\min(1, p(x)/q(x))$. Output distribution is **exactly** the big
model's; speedups of 2–3× when the draft agrees often.

## Quantization for serving

| Format | 350M | 7B | 70B | Typical quality cost |
|---|---|---|---|---|
| bf16 | ~700 MB | ~14 GB | ~140 GB | — |
| INT8 | ~350 MB | ~7 GB | ~70 GB | negligible |
| INT4 (GPTQ/AWQ) | ~200 MB | ~4 GB | ~40 GB | small, task-dependent |

Code: `src/lmfs/quantize.py` (fake-quant simulation + size math).
GGUF/llama.cpp for CPU/edge; vLLM for GPU serving with OpenAI-compatible
API. This repo also ships a zero-dependency HTTP server:

```bash
python3 -m lmfs.serve --checkpoint checkpoints/last.pt --port 8000
curl -X POST localhost:8000/generate -d '{"prompt": "The capital of France is"}'
# {"prompt": "The capital of France is", "completion": " Paris..."}
```

## Latency budget checklist

Time-to-first-token (prefill), tokens/sec (decode), p95 under load,
KV-cache memory per concurrent user, quantization level vs quality on
*your* eval set — measure all five before choosing hardware.
