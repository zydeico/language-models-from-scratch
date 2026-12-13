# 04 · Data: pipelines, dedup, mixture

## The intuition

The model is what it eats. A brilliant architecture trained on duplicated
spam learns duplicated spam. Frontier labs spend more effort on data
than on architecture tweaks — DeepSeek's public reports are the clearest
example of data quality as the moat.

## Format: JSONL, one document per line

```json
{"text": "Question: What is 83 + 16? Reasoning: 83 + 16 = 83 + 10 + 6 = 99. Answer: 99."}
{"text": "The capital of France is Paris. The capital of Brazil is Brasília."}
```

Documents are tokenized, joined with `<|endoftext|>`, and **packed**
into fixed-length blocks (`lmfs.data.pack_sequences`) so no GPU batch
contains padding. Sample data: `data/sample/` (64 pretraining rows,
20 SFT rows, 10 DPO pairs, formats documented there).

## Deduplication: exact and near

- **Exact**: hash the text, drop repeats (`dedup_exact`).
- **Near-duplicate**: MinHash. Shingle the document into 5-grams, keep
  the minimum hash under 64 hash functions; two documents with Jaccard
  similarity $J$ share a signature entry with probability $J$
  (`minhash_signature`, `estimated_jaccard` in `src/lmfs/data.py`).
  Pairs with estimated $J > 0.8$ are dropped. Duplicated data is worse
  than useless: it wastes compute and inflates memorization.

## Mixture design

A typical high-quality mixture (proportions of tokens):

| Source | Share | Why |
|---|---|---|
| Curated web (filtered) | 50–60% | breadth, world knowledge |
| Books / long-form | 10–15% | coherence, reasoning |
| Code | 15–25% | logic, structure (helps reasoning measurably) |
| Math / synthetic verified | 5–10% | step-by-step correctness |
| Multilingual | 5–15% | Spanish/others without catastrophic forgetting |

## Synthetic reasoning data (verified, not vibes)

`synthetic_reasoning_dataset` generates arithmetic, logic, extraction
and planning traces where **code computes every answer**, so a trace can
never teach a wrong result. This verify-then-train pattern — generate,
check with a program/test/proof, keep only correct traces — is the
engine behind modern reasoning models.

## Quality filters that matter

Language ID, perplexity filtering with a small reference model, URL/
blocklist filtering, PII scrubbing, benchmark decontamination
([09-evaluation.md](09-evaluation.md)). Order matters: dedup before
expensive filters.

## Code reference

`src/lmfs/data.py`, `scripts/prepare_data.py`:

```bash
python3 scripts/train_tokenizer.py
python3 scripts/prepare_data.py --seq-len 128
# documents=64 blocks=... seq_len=128 tokens=...
```

## Getting real data from Hugging Face

The sample data proves the pipeline; real training uses real corpora.
Install the optional dependencies and use the downloader, which
streams (no giant download) and writes this repo's JSONL format:

```bash
pip install -r requirements-data.txt
python3 scripts/download_hf_data.py --dataset roneneldan/TinyStories \
    --split train --limit 10000 --streaming \
    --output data/hf/tinystories-10k.jsonl
python3 scripts/train_tokenizer.py --input data/hf/tinystories-10k.jsonl --vocab-size 8192
python3 scripts/prepare_data.py --input data/hf/tinystories-10k.jsonl --seq-len 512
```

Dataset choices (TinyStories, WikiText, OpenWebText, FineWeb sample,
Cosmopedia, OpenAssistant for SFT, UltraFeedback for DPO), licenses,
gated datasets/tokens, streaming vs downloading, and conversion
examples: [12-running-locally.md](12-running-locally.md#real-data-from-hugging-face).
