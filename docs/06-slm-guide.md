# 06 · The SLM guide: a 350M model, end to end

*Companion to [Building a Small Language Model From Scratch](https://www.jdanvz.com/blog/building-a-small-language-model-from-scratch).*

## The intuition

A small language model is a pocket expert: not the smartest model in
the world, but yours — private, offline, instant, and cheap enough to
run on a phone or a laptop. The recipe below is the full journey:
tokenizer → data → training → alignment → quantization → serving.

## The recipe (preset `slm-350m`)

| Knob | Value |
|---|---|
| Parameters | ~316M exact ("350M class") |
| Layers / d_model / heads / KV heads | 24 / 1,024 / 16 / 4 (GQA) |
| Vocab | 49,152 (BPE) |
| Context | 4,096 (RoPE) |
| Norm / MLP | RMSNorm / SwiGLU (d_ff = 2,752) |
| Tokens (Chinchilla / over-trained) | ~7B / 20B+ |
| Peak LR | 3e-4, cosine to 3e-5, warmup 1% |
| Batch | ~0.5M tokens/step at scale |

## Sizes and formats

| Format | 350M weights | Notes |
|---|---|---|
| bf16 | ~700 MB | training/serving default |
| INT8 | ~350 MB | near-lossless with per-channel scales |
| INT4 | ~200 MB | GPTQ/AWQ; small quality cost, phone-class |

Checkpoint with AdamW state: ~4–5 GB. GGUF export for llama.cpp:
convert, then quantize to Q4_K_M (~200 MB) for on-device inference.

## Expected loss curve (healthy run)

| Phase | Train loss | Val perplexity |
|---|---|---|
| Step 0 | 10.8 = ln(49,152) | ~49,152 |
| Early (1% tokens) | ~4.5 | ~90 |
| Mid | ~2.9 | ~18 |
| End (over-trained) | ~2.4 | 10–13 |

## Hour by hour (single H100, realistic)

1. Tokenizer + data prep: hours, mostly filtering/dedup.
2. Smoke run (tiny preset, CPU): minutes — this repo's quickstart.
3. 350M pretrain on ~7–20B tokens: days on 1–8 H100s
   ($C = 6ND$: 350M × 20B ≈ $4.2\times10^{19}$ FLOPs).
4. SFT on 10k–100k chat examples: hours.
5. DPO on preference pairs: hours.
6. Quantize + eval + serve: an afternoon.

## What a 350M can and cannot do

Can: classification, extraction, summarization of short text, domain
chat after SFT, on-device assistants, RAG answerer with good retrieval.
Cannot: frontier reasoning, broad world knowledge, long-context
synthesis. Small is a feature when the job is narrow and the data is
yours — distill a big teacher into it ([08-alignment.md](08-alignment.md)).

## Code reference

`scripts/train_slm.py`, `src/lmfs/quantize.py`, `results/RESULTS.md`.
