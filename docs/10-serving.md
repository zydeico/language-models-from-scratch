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

## Export to GGUF and run with llama.cpp

`scripts/export_gguf.py` converts a checkpoint to GGUF (llama.cpp's
format) with a pure-Python writer (`src/lmfs/gguf.py`: header,
metadata, tensor infos, alignment — no numpy/torch needed to write or
inspect the container). Tensor names map to llama.cpp conventions
(`token_embd`, `blk.N.attn_q`, `blk.N.ffn_gate`, ...). Export F16,
then quantize with llama.cpp's own tool:

```bash
python3 scripts/export_gguf.py --checkpoint checkpoints/last.pt \
    --tokenizer checkpoints/tokenizer.json \
    --output model-f16.gguf --dtype f16
# wrote model-f16.gguf: N tensors, X MB, dtype=f16
# verified header: magic=GGUF version=3 tensors=N

# Quantize (build llama.cpp first: github.com/ggml-org/llama.cpp)
./llama-quantize model-f16.gguf model-q8_0.gguf Q8_0     # ~1 byte/param
./llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M # ~0.5 byte/param

# Run
./llama-cli -m model-q4_k_m.gguf -p "The capital of France is" -n 50
# The capital of France is Paris...
```

Q8_0 is near-lossless and the safe default; Q4_K_M roughly halves
the size again with small quality cost — measure both on your eval
set ([09-evaluation.md](09-evaluation.md)).

**Compatibility honesty**: the container, metadata, and architecture
(RMSNorm/RoPE/GQA/SwiGLU) match llama.cpp's llama implementation, but
llama.cpp tokenization expects SentencePiece/BPE vocab metadata
(`tokenizer.ggml.*`) and this repo's teaching BPE is not
byte-compatible with it. Treat exports as faithful weight containers
for inspection/conversion unless paired with a compatible vocab.
