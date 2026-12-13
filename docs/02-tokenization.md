# 02 · Tokenization: BPE from scratch

## The intuition

Cutting text into tokens is like cutting a cake so the popular slices
are big. Common chunks (" the", "ing", " model") become single tokens;
rare words are assembled from small pieces. Nothing is ever
unrepresentable: worst case, fall back to characters/bytes.

## Byte-pair encoding, step by step

1. Start with single characters (+ a `</w>` end-of-word marker).
2. Count every adjacent pair in the corpus.
3. Merge the most frequent pair into a new token.
4. Repeat until the vocabulary reaches the target size.

### Worked example

Corpus: `low lower lowest` (frequencies 5, 2, 1 in the classic example).

| Step | Most frequent pair | New token | "lowest" becomes |
|---|---|---|---|
| 0 | — | — | l o w e s t `</w>` |
| 1 | (l, o) | lo | lo w e s t `</w>` |
| 2 | (lo, w) | low | low e s t `</w>` |
| 3 | (e, s) | es | low es t `</w>` |

Encoding replays the merges **in learned order** (rank order), which is
why the merge list, not just the vocab, is part of the tokenizer file.

## Why vocab size is a trade-off

- Bigger vocab → shorter sequences (cheaper attention, $O(T^2)$) but a
  bigger embedding table: $V \times d$ parameters. At $V=49{,}152$,
  $d=1024$: 50M parameters, ~14% of a 350M model.
- Smaller vocab → longer sequences, more compute per word, worse
  compression of code/numbers.
- Production sweet spots: 32k–128k. This repo uses 49,152 for the
  SLM/LLM presets so $\ln(V) \approx 10.8$ everywhere in the docs.

## Special tokens

`<|endoftext|>`, `<|system|>`, `<|user|>`, `<|assistant|>` are reserved
ids that never split. They delimit documents and chat turns
([08-alignment.md](08-alignment.md)).

## Code reference

`src/lmfs/tokenizer.py` — pure-Python BPE train/encode/decode/save/load.
`scripts/train_tokenizer.py` trains it on JSONL.

```bash
python3 scripts/train_tokenizer.py --vocab-size 512
# vocab=... saved=checkpoints/tokenizer.json sample_ids=[...]
python3 -m lmfs.tokenizer   # self-demo with roundtrip check
```

## Expected output

```text
vocab: 44 | ids: [23, 20, 30, 20, 39] | roundtrip: 'the model learns'
```

Roundtrip must be exact: `decode(encode(text)) == text`.
