# 08 · Alignment: SFT, DPO, RLHF, reasoning traces

## The intuition

Pretraining makes a model that *continues text*. Alignment makes it an
assistant that *answers helpfully and safely*. Three stages, in order:
teach manners (SFT), teach taste (preferences), teach thinking
(verified reasoning traces).

## SFT: loss on assistant tokens only

Format with the chat template, mask everything except the assistant
span with label `-100`:

```text
<|system|>You are a helpful assistant.<|endoftext|>
<|user|>What is the capital of France?<|endoftext|>
<|assistant|>The capital of France is Paris.<|endoftext|>
```

10k–100k high-quality examples beat 1M scraped ones. Code:
`src/lmfs/sft.py`, data: `data/sample/sft.jsonl` (20 rows).

## DPO: preferences without a reward model

Given chosen $y_w$ and rejected $y_l$ answers, DPO (Rafailov et al.
2023) optimizes directly against a frozen reference policy $\pi_{ref}$:

$$\mathcal{L}_{DPO} = -\log \sigma\!\left(\beta\left[
\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} -
\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)$$

$\beta \approx 0.1$ controls how far the policy may drift. Equal
answers → loss $= \ln 2 \approx 0.693$ (unit-tested in
`tests/test_scaling.py`). Code: `src/lmfs/dpo.py`, data:
`data/sample/dpo.jsonl` (10 pairs).

## RLHF (PPO) and when to use it

RLHF trains a reward model on preferences, then PPO-optimizes the
policy against it with a KL penalty. More moving parts, more reward
hacking surface, but it can optimize things DPO cannot (e.g. verifiable
rewards in RL with unit tests / proof checkers — the modern reasoning
recipe). Rule of thumb: DPO first; RL when you have a verifier.

## Reasoning traces

Train on step-by-step traces whose final answers are **verified by
code** (arithmetic, unit tests, symbolic checkers), then let the model
generate its own traces and keep the correct ones (rejection sampling /
self-distillation). `synthetic_reasoning_dataset` in `src/lmfs/data.py`
is the toy version: arithmetic, logic, extraction, planning, every
answer computed, never guessed.

## Distillation

A big teacher labels data (answers, traces, preferences); a small
student trains on it. This is how a 350M SLM punches above its weight
in one domain. Mind the teacher's license/terms.

## Expected outputs

- After SFT: answers in chat format, stops at `<|endoftext|>`.
- After DPO: chosen-style answers win; implicit reward margin > 0.
- Failure mode to watch: length hacking (longer ≠ better) — normalize
  or cap lengths in preference data.
