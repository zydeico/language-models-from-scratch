# 09 · Evaluation: perplexity, benchmarks, contamination

## The intuition

Perplexity is the model's report card on held-out text; benchmarks are
exams. Both lie if the exam questions leaked into the textbook
(contamination) or if you only test what the model is good at.

## Perplexity

$$\text{PPL} = e^{\mathcal{L}}$$

Loss 2.4 → PPL ≈ 11: as surprised as choosing among ~11 equally likely
tokens. Compare PPL only within the same tokenizer and test set.
Code: `src/lmfs/evaluate.py`, `scripts/evaluate.py`.

## The three layers of evaluation

1. **Intrinsic**: val loss/PPL per data slice (code, math, Spanish,
   long-context). Catches regressions benchmarks miss.
2. **Benchmarks**: MMLU-style knowledge, GSM8K-style math, HumanEval-
   style code (execute the tests), instruction-following checks.
   Report prompts, temperature, and shot count — results without them
   are marketing.
3. **Human / product**: blind A/B on real tasks, latency, cost per
   answer, failure taxonomy. The only layer users feel.

## Contamination

If benchmark items (or near-duplicates) are in training data, scores
inflate silently. Defenses: n-gram overlap checks against eval sets
before training, MinHash near-dedup ([04-data.md](04-data.md)),
canary strings, and private held-out sets refreshed over time.

## Expected results (this repo's scale)

| Model | Val loss | PPL | What it can do |
|---|---|---|---|
| Tiny (CPU demo) | ~2.4 on sample data | ~11 | memorize sample patterns |
| 350M over-trained | ~2.4 on web text | 10–13 | narrow tasks, RAG answers |
| 7B | ~2.0 | ~7.4 | general assistant |
| 70B | ~1.7 | ~5.5 | frontier-adjacent reasoning |

Numbers are orientation, not promises: data quality moves them more
than architecture tweaks.
