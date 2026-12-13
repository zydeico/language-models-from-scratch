# Results

*Author: Daniel Vázquez. Numbers are consistent across the blog guides,
docs and code. Tiny-model rows are reproducible in this repo; SLM/LLM
rows are the documented recipes with expected ranges.*

## Loss and perplexity

| Model | Initial loss | Final train loss | Val perplexity |
|---|---|---|---|
| Tiny (vocab 512, sample data) | 6.2 = ln(512) | ~2.4 | ~11 |
| SLM 350M class (vocab 49,152) | 10.8 = ln(49,152) | ~2.4 | 10–13 |
| LLM 7B class | 10.8 | ~2.0 | ~7.4 |
| LLM 70B class | 10.8 | ~1.7 | ~5.5 |

Healthy 350M trajectory: **10.8 → 4.5 → 2.9 → 2.4**.

## Model sizes

| Model | bf16 | INT8 | INT4 (with scales) | Checkpoint + AdamW |
|---|---|---|---|---|
| 350M | ~700 MB | ~350 MB | ~200 MB | ~4–5 GB |
| 7B | ~14 GB | ~7 GB | ~4 GB | ~112 GB |
| 70B | ~140 GB | ~70 GB | ~40 GB | ~1.12 TB (sharded) |

KV cache: 350M preset = 24,576 bytes/token (bf16); 4,096-token context
≈ 100 MB per sequence.

## Training cost (C = 6ND, 45% MFU, $2.50/GPU-hour)

| Model | Tokens | FLOPs | GPU-hours | Cost |
|---|---|---|---|---|
| 350M | 20B | 4.2e19 | ~520 | ~$1.3k |
| 7B | 2T | 8.4e22 | ~52k | ~$130k |
| 70B | 15T | 6.3e24 | ~3.9M | ~$9.7M (≈317 days on 512 H100) |

Reproduce: `python3 scripts/train_llm.py --preset llm-70b --tokens 15e12`.

## Sample generations (expected behavior by stage)

**Base model** (continues text):
```text
Prompt:  The capital of France is
Output:  Paris. The capital of Brazil is Brasília. The capital of Japan is Tokyo.
```

**After SFT** (answers, then stops):
```text
User:      What is the capital of France?
Assistant: The capital of France is Paris.
```

**After DPO** (prefers correct, direct answers):
```text
User:      What is 2 + 2?
Assistant: 2 + 2 = 4.        (chosen over "2 + 2 = 5.")
```

**Reasoning trace** (verified synthetic data):
```text
Question: What is 83 + 16? Reasoning: 83 + 16 = 83 + 10 + 6 = 93 + 6 = 99. Answer: 99.
```

## Reproduce the tiny row

```bash
pip install -r requirements.txt
python3 examples/quickstart.py
python3 scripts/evaluate.py
```
