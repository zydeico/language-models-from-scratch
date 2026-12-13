# 12 · Running locally: specs, setup, and Hugging Face data

*Author: Daniel Vázquez · [jdanvz.com](https://www.jdanvz.com)*

Everything in this repo runs on your own machine. No API keys, no cloud
account, no downloads required for the first model. This chapter gives
you the minimum hardware for each tier, the exact commands, and how to
bring in real training data from Hugging Face when the bundled sample
data is no longer enough.

## The intuition

Think of the tiers as kitchen sizes. The tokenizer is a knife: it works
anywhere. The tiny model is a cupcake: a laptop oven is plenty. The
350M SLM is a cake: you want a real oven (a GPU). A 7B model is a
restaurant kitchen, and 70B is a factory — you do not train it at home,
you estimate its cost with `scripts/train_llm.py` and rent the factory.

## Hardware specs by tier

### Minimum vs recommended

| Tier | What you do | RAM (min → rec.) | VRAM | Disk free | CPU / GPU examples | Expected time |
|---|---|---|---|---|---|---|
| (a) Tokenizer, data, tests | BPE training, data prep, test suite, scaling math | 2 GB → 4 GB | none | 1 GB | Any modern CPU; M1 MacBook Air; old ThinkPad | seconds |
| (b) Tiny model (~0.8M) | `examples/quickstart.py`, train + generate on CPU | 4 GB → 8 GB | none (CPU) or any | 2 GB | M1/M2/M3 Mac, Ryzen 5, Intel i5 (8th gen+) | 1–5 min for 200 steps |
| (c) SLM 350M fine-tune / train | Full fine-tune or pretrain the SLM preset | 16 GB → 32 GB | 8 GB → 16–24 GB | 20–50 GB (data + checkpoints ~4–5 GB each) | RTX 3060 12 GB (min, small batch), RTX 4070/4090, M2/M3 Pro/Max 32 GB unified | Fine-tune: minutes–hours. Pretrain 20B tokens: days–weeks on one GPU — use a subset locally |
| (d) 7B | Fine-tune (full or LoRA), inference, short pretrain runs | 32 GB → 64 GB | 24 GB → 40–80 GB | 100 GB+ | RTX 4090 24 GB (LoRA / 8-bit), A100 40/80 GB, H100 80 GB, M3 Max 64–128 GB | LoRA fine-tune: hours. Full pretrain: cluster territory |
| (e) 70B | Cost estimation locally; training on a cluster | 128 GB+ (inference, quantized) | 8×80 GB minimum to train | 1 TB+ | 512× H100 for the 15T-token recipe in [07-llm-guide.md](07-llm-guide.md); inference: 2× RTX 4090 (INT4) or M2 Ultra 192 GB | ~317 days on 512 H100 at 45% MFU (~$9.7M); locally: dry-run only |

Rules of thumb behind the table:

- **Training memory ≈ 16 bytes/parameter** (bf16 weights + grads, fp32
  master weights, Adam moments): 350M → ~5.6 GB, 7B → ~112 GB,
  70B → ~1.12 TB. That is why 7B full training does not fit on one
  consumer GPU and 70B needs ZeRO/FSDP sharding.
- **Inference memory ≈ weights only**: bf16 = 2 bytes/param,
  INT8 = 1, INT4 ≈ 0.5. A 7B model is ~14 GB bf16, ~7 GB INT8,
  ~4 GB INT4, plus KV cache (see [10-serving.md](10-serving.md)).
- **Apple Silicon**: RAM is unified, so "VRAM" = system RAM. An
  M1 with 8 GB runs tiers (a)–(b) comfortably and can fine-tune the
  SLM slowly with small batches; 16 GB+ is the comfortable floor
  for tier (c). PyTorch uses the MPS backend automatically.
- **Disk**: checkpoints are the silent killer. One SLM checkpoint with
  optimizer state is ~4–5 GB; keep `checkpoint_dir` on a drive with
  room, and delete old checkpoints.

### Software requirements

| Requirement | Minimum | Notes |
|---|---|---|
| OS | macOS 12+, Ubuntu 20.04+, Windows 10/11 (WSL2 recommended) | Native Windows works for tiers (a)–(b); CUDA training is smoothest on Linux/WSL2 |
| Python | 3.10+ | 3.11/3.12 recommended; check with `python3 --version` |
| PyTorch | 2.2+ | CPU wheel for tiers (a)–(b); CUDA wheel matching your driver for (c)+; MPS build ships in the standard macOS wheel |
| CUDA | 11.8+ (12.1+ recommended) | Only for NVIDIA GPUs. The PyTorch wheel bundles its own CUDA runtime — your *driver* must be new enough, you do not need the CUDA toolkit |
| Git | any recent | Plus `git-lfs` only if you clone dataset repos directly (below) |
| Optional | `datasets`, `huggingface_hub` | Only for Hugging Face downloads: `pip install -r requirements-data.txt` |

## Step-by-step local setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/zydeico/language-models-from-scratch.git
cd language-models-from-scratch
python3 -m venv .venv
source .venv/bin/activate        # Windows (PowerShell): .venv\Scripts\Activate.ps1
python3 -m pip install --upgrade pip
```

### 2. Install dependencies

```bash
pip install -r requirements.txt          # torch + numpy
pip install -r requirements-data.txt     # optional: Hugging Face datasets
pip install pytest                       # optional: test runner
```

On an NVIDIA machine, if `pip` installs a CPU-only torch, install the
CUDA wheel explicitly (pick the CUDA version your driver supports):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. Verify the install

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
# 2.x.x True False     <- NVIDIA GPU visible
# 2.x.x False True     <- Apple Silicon (MPS) visible
# 2.x.x False False    <- CPU only: fine for tiers (a)-(b)
```

### 4. Run the tests

```bash
python3 -m pytest tests -q
# .................                              [100%]
# 17 passed in a few seconds (model tests need torch; the rest do not)
```

### 5. Quickstart: train a tiny model and generate

```bash
python3 examples/quickstart.py
# tiny model: 0.84M params, vocab 318, 19 blocks
# step 0 loss ~5.8 ... step 199 loss ~2.4
# The capital of France is -> Paris...
```

Loss starts near $\ln(\text{vocab})$ (pure guessing) and falls as the
model learns the sample data. This writes `checkpoints/tokenizer.json`
and `checkpoints/last.pt`, which the next commands reuse.

### 6. Train the tokenizer and prepare data explicitly

```bash
python3 scripts/train_tokenizer.py --vocab-size 512
# vocab=318 saved=checkpoints/tokenizer.json sample_ids=[...]

python3 scripts/prepare_data.py --seq-len 128
# documents=64 blocks=19 seq_len=128 tokens=2432
```

### 7. Train, generate, evaluate

```bash
python3 scripts/train_slm.py --preset tiny --steps 200
# preset=tiny params=0.8M vocab=318 blocks=19
# step ... loss falling ...
# sample: The capital of France is Paris...

python3 scripts/generate.py --prompt "The capital of Brazil is"
# The capital of Brazil is Brasília...

python3 scripts/evaluate.py
# {'loss': 2.4..., 'perplexity': 11...}   (exact numbers vary by run)
```

Scale the same commands up when you have the hardware, e.g.
`--preset slm-350m --steps 1000 --batch-size 8` on a GPU. For 7B/70B,
`scripts/train_llm.py` is an honest dry-run cost estimator, not a
cluster launcher:

```bash
python3 scripts/train_llm.py --preset llm-70b --tokens 15e12
# FLOPs C=6ND = 6.300e+24 | 317 days on 512 GPUs at 45% MFU | $9.7M
```

### 8. Serve and chat

```bash
# Terminal 1: zero-dependency HTTP server
python3 -m lmfs.serve --checkpoint checkpoints/last.pt --port 8000
# Serving on http://localhost:8000  (POST /generate)

# Terminal 2:
curl -X POST localhost:8000/generate -d '{"prompt": "The capital of France is"}'
# {"prompt": "The capital of France is", "completion": " Paris..."}

# Or chat in the terminal:
python3 examples/chat_cli.py
# Chat ready. Ctrl-C to exit.
# you> What is 2 + 2?
# model> 2 + 2 = 4.
```

## Real data from Hugging Face

The bundled `data/sample/` (64 rows) proves the pipeline. Real training
needs real corpora. [Hugging Face Datasets](https://huggingface.co/datasets)
is the standard source. Install the optional dependencies first:

```bash
pip install -r requirements-data.txt   # datasets + huggingface_hub
```

### Datasets that fit this repo

| Dataset | Hub id | Config | Good for | Size warning |
|---|---|---|---|---|
| TinyStories | `roneneldan/TinyStories` | — | First real pretrain; simple English stories, trains a coherent tiny/SLM model fast | ~2 GB full; stream + limit |
| WikiText | `Salesforce/wikitext` | `wikitext-103-raw-v1` (or `-2-` for small) | Classic LM benchmark, clean Wikipedia text | 103: ~500 MB; 2: ~12 MB |
| OpenWebText | `Skylion007/openwebtext` | — | GPT-2-style web pretraining | ~40 GB — stream and subsample, never blind-download |
| FineWeb (sample) | `HuggingFaceFW/fineweb` | `sample-10BT` | Modern filtered web data, DeepSeek-era quality bar | Sample is still ~28 GB; stream + limit |
| Cosmopedia | `HuggingFaceTB/cosmopedia` | `stories`, `wikihow`, `openstax`, … | Synthetic textbook-style data | Per-config GBs; stream + limit |
| OpenAssistant | `openassistant/oasst2` | — | SFT / chat alignment (needs tree flattening, see below) | Small (~100 MB) |
| UltraFeedback DPO pairs | `argilla/ultrafeedback-binarized-preferences-cleaned` | — | DPO preference pairs (`--format dpo`) | ~1–2 GB |

Always check the dataset card for its **license and terms** before
training anything you will publish or sell. Some datasets are
research-only, some require attribution, and gated datasets require
accepting terms on the Hub first. The license of the data follows
your model.

### Option A: this repo's downloader (recommended)

`scripts/download_hf_data.py` downloads (or streams) a dataset and
writes it directly in this repo's JSONL format:

```bash
# 10,000 TinyStories, streamed — no 2 GB download, seconds to start
python3 scripts/download_hf_data.py \
    --dataset roneneldan/TinyStories --split train \
    --limit 10000 --streaming \
    --output data/hf/tinystories-10k.jsonl
# dataset=roneneldan/TinyStories config=None split=train streaming=True ...
#   ... 1,000 rows written
# done: rows=10,000 skipped=0 output=data/hf/tinystories-10k.jsonl size=~8 MB

# WikiText-103 needs its config name
python3 scripts/download_hf_data.py \
    --dataset Salesforce/wikitext --config wikitext-103-raw-v1 \
    --split train --output data/hf/wikitext103.jsonl

# FineWeb sample: ALWAYS stream + limit unless you mean it
python3 scripts/download_hf_data.py \
    --dataset HuggingFaceFW/fineweb --config sample-10BT \
    --split train --limit 50000 --streaming \
    --output data/hf/fineweb-50k.jsonl

# Preference pairs for DPO
python3 scripts/download_hf_data.py \
    --dataset argilla/ultrafeedback-binarized-preferences-cleaned \
    --split train --limit 5000 --format dpo \
    --output data/hf/dpo.jsonl
```

Then train on the result exactly like the sample data:

```bash
python3 scripts/train_tokenizer.py --input data/hf/tinystories-10k.jsonl --vocab-size 8192
python3 scripts/prepare_data.py    --input data/hf/tinystories-10k.jsonl --seq-len 512
python3 scripts/train_slm.py --preset tiny --data data/hf/tinystories-10k.jsonl --steps 500
```

Flags: `--dataset` (required), `--config`, `--split`, `--limit`,
`--text-field` (column name if auto-detection fails), `--format`
(`text`/`sft`/`dpo`), `--streaming`, `--output` (required),
`--min-chars`. Run `python3 scripts/download_hf_data.py --help` for
the full list.

### Option B: the `datasets` library directly

```python
from datasets import load_dataset

# Download (cached in ~/.cache/huggingface after the first time)
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
print(ds)                 # Dataset({features: ['text'], num_rows: 1801351})
print(ds[0]["text"][:200])

# Stream instead: rows arrive over the network, nothing big hits disk.
# This is how you subsample a 40 GB corpus on a laptop.
stream = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
for i, row in enumerate(stream):
    if i >= 5:
        break
    print(row["text"][:120])
```

**Streaming vs downloading**: download when the dataset is small and
you will reuse it (cache makes reruns instant); stream when it is
large or you only need a slice (`--limit`). Streaming needs a network
connection every run; downloading needs the disk up front.

### Option C: `huggingface-cli` and git clone

```bash
# Log in once (needed for gated/private datasets). Paste a token from
# huggingface.co/settings/tokens. NEVER commit the token to git.
huggingface-cli login

# Download specific files from a dataset repo
huggingface-cli download Salesforce/wikitext --repo-type dataset \
    --local-dir data/hf/wikitext-raw

# Or clone the dataset repo itself (needs git-lfs for the big files)
git lfs install
git clone https://huggingface.co/datasets/roneneldan/TinyStories data/hf/TinyStories
```

### Converting any dataset to this repo's JSONL format

The repo's format is one JSON object per line
(`data/sample/README.md`): `{"text": ...}` for pretraining,
`{"system", "user", "assistant"}` for SFT,
`{"prompt", "chosen", "rejected"}` for DPO. Conversion is a small
loop — here is OpenAssistant (a conversation *tree*, so it needs
flattening to root→leaf paths, simplified to prompt/response pairs):

```python
import json
from datasets import load_dataset

ds = load_dataset("openassistant/oasst2", split="train")
by_id = {row["message_id"]: row for row in ds}

with open("data/hf/oasst2-sft.jsonl", "w", encoding="utf-8") as fh:
    for row in ds:
        if row["role"] != "assistant" or not row["parent_id"]:
            continue
        parent = by_id.get(row["parent_id"])
        if parent and parent["role"] == "prompter" and row["lang"] == "en":
            fh.write(json.dumps({
                "system": "You are a helpful assistant.",
                "user": parent["text"],
                "assistant": row["text"],
            }, ensure_ascii=False) + "\n")
print("wrote data/hf/oasst2-sft.jsonl")
```

The same pattern works for any dataset: load, map each row to one of
the three record shapes, write JSONL, then point
`train_tokenizer.py` / `prepare_data.py` / `train_slm.py` at it.

### Gated datasets, tokens, and disk warnings

- **Gated datasets** (e.g. some Llama-family or curated corpora):
  open the dataset page, accept the terms, then `huggingface-cli
  login` or `export HF_TOKEN=hf_...`. The downloader script reads
  `HF_TOKEN` automatically. **Never commit a token**, never paste it
  into code you share; use the environment variable or the CLI login
  (stored in `~/.cache/huggingface`).
- **Disk**: the HF cache (`~/.cache/huggingface`) keeps every
  download. A few careless full downloads of web corpora = 100 GB+.
  Check sizes on the dataset card first, prefer `--streaming
  --limit`, and clean up with `huggingface-cli delete-cache`.
- **Subsampling** is normal and correct: 10k TinyStories teaches a
  tiny model real English structure; you do not need 15T tokens to
  learn how training works. Scale data only when the loss curve
  tells you the model has memorized what it has.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch × seq-len too big for VRAM; 16 B/param training state | Lower `--batch-size`, then `--seq-len`; use bf16; for 7B use LoRA/8-bit or a bigger GPU |
| Training is painfully slow on CPU | Tier (c)+ workload on tier (b) hardware | Stay with `--preset tiny` locally; rent a GPU hour for SLM runs; check `torch.cuda.is_available()` / MPS is actually True |
| MPS errors / `not implemented for MPS` | An op without an MPS kernel | `export PYTORCH_ENABLE_MPS_FALLBACK=1` to fall back per-op to CPU; update PyTorch |
| `torch.cuda.is_available()` is False on an NVIDIA box | CPU wheel installed, or driver too old for the wheel's CUDA | Reinstall the CUDA wheel (step 2); update the NVIDIA driver; verify with `nvidia-smi` |
| CUDA version mismatch errors | Wheel CUDA > driver CUDA | Install the wheel matching your driver, e.g. `--index-url https://download.pytorch.org/whl/cu118` |
| Disk full during download/checkpointing | HF cache + checkpoints (~4–5 GB each at 350M) | `huggingface-cli delete-cache`; stream + `--limit`; prune `checkpoints/` |
| Gibberish generation / shape errors after retraining tokenizer | Tokenizer vocab ≠ checkpoint vocab: the embedding table no longer matches | Always pair a checkpoint with the tokenizer it was trained with; retrain both together; check `vocab=` in the train output |
| `ModuleNotFoundError: datasets` | Optional data deps not installed | `pip install -r requirements-data.txt` |
| 401 / gated-repo error from Hugging Face | Terms not accepted or no token | Accept terms on the dataset page; `huggingface-cli login`; never commit the token |
| Loss stuck at ~ln(vocab) | LR too low/high, or data pipeline feeding padding/empties | Check the prepared blocks count; try the default LR; inspect a few JSONL rows by hand |

## Where to go next

- Data design and mixtures: [04-data.md](04-data.md)
- The 350M recipe end to end: [06-slm-guide.md](06-slm-guide.md)
- Scaling to 7B/70B and MoE: [07-llm-guide.md](07-llm-guide.md),
  [13-moe.md](13-moe.md)
- Long context and FlashAttention: [14-flash-attention-yarn.md](14-flash-attention-yarn.md)
- Serving and GGUF export: [10-serving.md](10-serving.md)
