# Language Models From Scratch

### Build a Small Language Model. Understand a Large one. Own both.

**Author: Daniel Vázquez** · [jdanvz.com](https://www.jdanvz.com) ·
Companion code for
[Building a Small Language Model From Scratch](https://www.jdanvz.com/blog/building-a-small-language-model-from-scratch)
and
[Building a Large Language Model](https://www.jdanvz.com/blog/building-a-large-language-model)

A reference implementation of a modern decoder-only transformer —
BPE tokenizer, RoPE, grouped-query attention, RMSNorm, SwiGLU, KV-cache
generation, SFT, DPO, quantization, serving, and LangChain integration —
written to be read. Every concept is explained three ways: an intuition
a child can follow, the mathematics an engineer can verify, and code
you can run on a laptop CPU in minutes, with no downloads.

## What you will build

| Stage | You get | Where |
|---|---|---|
| Tokenizer | BPE from scratch, pure Python | `src/lmfs/tokenizer.py` |
| Model | RoPE + GQA + RMSNorm + SwiGLU transformer | `src/lmfs/model.py` |
| Data | JSONL, dedup (MinHash), packing, verified reasoning traces | `src/lmfs/data.py` |
| Training | AdamW, cosine LR, clipping, exact-resume checkpoints | `src/lmfs/train.py` |
| Alignment | SFT (assistant-only loss), DPO, reasoning traces | `src/lmfs/sft.py`, `dpo.py` |
| Serving | KV-cache generation, HTTP server, quantization math | `src/lmfs/serve.py`, `quantize.py` |
| Integration | LangChain chat model, chains, RAG example | `src/lmfs/langchain_llm.py` |

## Quickstart (CPU, minutes)

```bash
git clone https://github.com/zydeico/language-models-from-scratch.git
cd language-models-from-scratch
pip install -r requirements.txt        # torch + numpy
python3 examples/quickstart.py         # train a tiny model, generate text
python3 -m pytest tests -q             # tokenizer/data/scaling tests need no torch
```

Expected: loss falls from $\ln(\text{vocab})$ (pure guessing) toward ~2.4,
then the model completes prompts from the sample data. No GPU, no
downloads, no API keys.

Scale up with presets — same code, bigger recipe card:

```bash
python3 scripts/train_slm.py --preset tiny --steps 200
python3 scripts/train_llm.py --preset llm-70b --tokens 15e12   # dry-run cost ledger
# FLOPs C=6ND = 6.300e+24 | 317 days on 512 GPUs at 45% MFU | $9.7M
```

## Run it locally

Minimum specs: any modern laptop (4 GB RAM, no GPU) trains the tiny
model; the 350M SLM wants 16 GB RAM + an 8–16 GB GPU (RTX 3060/4090,
M2/M3 Pro); 7B fine-tuning wants 24 GB VRAM; 70B is a cluster job
(cost-estimated locally). Python 3.10+, PyTorch 2.2+.

```bash
git clone https://github.com/zydeico/language-models-from-scratch.git
cd language-models-from-scratch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 examples/quickstart.py
```

Full guide — specs by tier, step-by-step setup, Hugging Face datasets
(TinyStories, WikiText, FineWeb, …), streaming vs downloading,
troubleshooting: [docs/12-running-locally.md](docs/12-running-locally.md).

## Architecture

```mermaid
flowchart TD
    A[Text] --> B[BPE Tokenizer<br/>vocab 49,152]
    B --> C[Token Embeddings<br/>d_model]
    C --> D[Transformer Block × N]
    subgraph D2 [Each block]
        E[RMSNorm] --> F[GQA Attention<br/>RoPE · KV cache]
        F --> G[Residual +]
        G --> H[RMSNorm] --> I[SwiGLU MLP]
        I --> J[Residual +]
    end
    D --> K[Final RMSNorm]
    K --> L[LM Head · tied embeddings]
    L --> M[Next-token probabilities]
    M -->|sample / greedy| A
```

## Results at a glance

| Model | Params | bf16 | INT8 | INT4 | Val loss | PPL |
|---|---|---|---|---|---|---|
| Tiny (this repo, CPU) | 0.8M | 2 MB | 1 MB | ~1 MB | ~2.4* | ~11* |
| SLM preset | ~316M ("350M class") | ~700 MB | ~350 MB | ~200 MB | ~2.4 | 10–13 |
| LLM preset | ~7B class | ~14 GB | ~7 GB | ~4 GB | ~2.0 | ~7.4 |
| LLM preset | ~70B class | ~140 GB | ~70 GB | ~40 GB | ~1.7 | ~5.5 |

\*On the bundled sample data. Full tables, loss curves, cost ledger and
sample generations: [results/RESULTS.md](results/RESULTS.md).
Initial loss sanity check: $\ln(49152) \approx 10.8$.

## Private chat server & GUI

Serve **your own SLM** — and only your SLM — from your own machine,
with a browser chat GUI. **No external APIs, no telemetry, no CDNs:
prompts never leave your server, and it works offline / air-gapped.**

```bash
pip install -r requirements.txt -r server/requirements-server.txt
MODEL_CHECKPOINT=checkpoints/last.pt TOKENIZER_PATH=checkpoints/tokenizer.json \
  make serve-chat
# open http://127.0.0.1:8000
```

The GUI (no build step, vanilla JS) has streaming replies, message
bubbles with code blocks and copy buttons, temperature/top-p/
max-tokens sliders, an editable system prompt, dark/light mode, and a
clear demo-mode banner when no checkpoint is loaded yet. The server
exposes this project's own plain endpoints — `POST /chat`,
`POST /chat/stream` (SSE), `GET /health`, `GET /model` — with an
optional owner `API_KEY`. Private-first defaults: binds to
`127.0.0.1`; reach it from your devices over LAN, Tailscale, or
WireGuard, or run it in Docker on your own VPS.

Guides: [15 · Private chat server](docs/15-deploy-chat-server.md) ·
[16 · Private deployment costs](docs/16-deployment-costs.md)
(home hardware ~$0–10/mo, own VPS ~$5–15/mo, estimates Dec 2026).


## Documentation

1. [Foundations](docs/01-foundations.md) — what an LM is, tokens, embeddings
2. [Tokenization](docs/02-tokenization.md) — BPE from scratch, worked example
3. [Architecture](docs/03-architecture.md) — attention algebra, RoPE, GQA, KV math
4. [Data](docs/04-data.md) — pipelines, MinHash dedup, mixture design
5. [Training](docs/05-training.md) — AdamW, cosine, scaling laws $C=6ND$, Chinchilla
6. [SLM guide](docs/06-slm-guide.md) — the 350M recipe end to end
7. [LLM guide](docs/07-llm-guide.md) — 7B/70B/MoE, ZeRO/TP/PP/EP, cost ledger
8. [Alignment](docs/08-alignment.md) — SFT, DPO, RLHF, reasoning traces
9. [Evaluation](docs/09-evaluation.md) — perplexity, benchmarks, contamination
10. [Serving](docs/10-serving.md) — prefill/decode, continuous batching, speculative decoding
11. [LangChain](docs/11-langchain.md) — your model in chains, agents, RAG
12. [Running locally](docs/12-running-locally.md) — specs, setup, Hugging Face data
13. [MoE](docs/13-moe.md) — mixture-of-experts implementation
14. [FlashAttention + YaRN](docs/14-flash-attention-yarn.md) — fast attention, 4k→32k context
15. [Private chat server](docs/15-deploy-chat-server.md) — GUI + /chat API, no external APIs
16. [Private deployment costs](docs/16-deployment-costs.md) — own hardware/VPS, LAN, Tailscale/WireGuard
17. [Glossary](docs/glossary.md) — 45+ terms, one line each

Notebooks: [tokenizer](notebooks/01_tokenizer.ipynb) ·
[train tiny model](notebooks/02_train_tiny_model.ipynb) ·
[scaling laws](notebooks/03_scaling_laws.ipynb) ·
[alignment/DPO](notebooks/04_alignment_dpo.ipynb)

## Roadmap

- [x] BPE tokenizer, transformer, training, SFT, DPO, quantization, serving
- [x] LangChain wrapper + RAG example
- [x] MoE layer implementation (`src/lmfs/moe.py`, [docs/13-moe.md](docs/13-moe.md))
- [x] FlashAttention kernel notes and long-context (YaRN) example ([docs/14-flash-attention-yarn.md](docs/14-flash-attention-yarn.md))
- [x] GGUF export script for llama.cpp (`scripts/export_gguf.py`)
- [x] Private chat server + GUI (`server/`, [docs/15](docs/15-deploy-chat-server.md)) — self-hosted SLM only, no external APIs
- [ ] Spanish (es-MX) documentation mirror

## Citation

```bibtex
@software{vazquez2026lmfs,
  author = {Vázquez, Daniel},
  title  = {Language Models From Scratch: SLM and LLM Reference Implementation},
  year   = {2026},
  url    = {https://www.jdanvz.com/blog/building-a-small-language-model-from-scratch}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE). Use it, teach with it, ship with it.
Attribution appreciated.

**Daniel Vázquez** · [jdanvz.com](https://www.jdanvz.com)
