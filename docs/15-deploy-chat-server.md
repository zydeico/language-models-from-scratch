# 15 · Private chat server (GUI + /chat API)

You trained a small language model. This chapter serves **that model
itself** — tiny / 350M class, CPU-feasible — from your own machine,
with a chat GUI in the browser.

**Privacy, explicitly:** there are **no external APIs** anywhere in
this stack. No third-party inference, no telemetry, no external CDNs
or fonts. Prompts never leave your server, generation happens in
process from a local checkpoint, and the whole thing works **offline
and air-gapped**. The only network traffic is between your browser
and your own server.

Intuition: the checkpoint is a brain in a jar. The **engine**
(`server/engine.py`) is the life-support — loading weights, formatting
the chat template, sampling token by token. The **app**
(`server/app.py`) is the receptionist — HTTP, optional owner key, rate
limits. The **GUI** (`server/static/`) is the face. Swap any layer
without touching the others.

## Architecture

```mermaid
flowchart LR
    B[Your browser GUI<br/>server/static] -->|SSE stream| A[FastAPI app<br/>server/app.py]
    A -->|owner key · rate limit · metrics| E[ChatEngine<br/>server/engine.py]
    E --> M[Local checkpoint .pt<br/>+ tokenizer.json]
    E -.->|no checkpoint| D[Demo mode<br/>echo replies + banner]
    T[LAN / Tailscale / WireGuard<br/>your private network] --> A
```

Design choices, and why:

- **Private-first defaults.** The Makefile and `python3 -m server.app`
  bind to `127.0.0.1`. Docker Compose publishes on localhost only.
  You opt in to wider access (LAN, VPN, your own VPS) deliberately.
- **Framework-independent engine.** Generation imports neither FastAPI
  nor (until a checkpoint loads) torch. Tests and the stdlib fallback
  reuse it.
- **Demo mode is explicit, never silent.** With no checkpoint the GUI
  works end to end — streaming included — but shows a banner and
  `/health` reports `"mode": "demo"`. Verify a deployment before
  training finishes; never mistake echo replies for your model.
- **Plain endpoints of this project.** `POST /chat` and
  `POST /chat/stream`, nothing else to learn, nothing phoning home.
- **No build step, no CDNs.** Three static files; works air-gapped.

## Run it locally

### Option A — uvicorn (recommended)

```bash
pip install -r requirements.txt -r server/requirements-server.txt
make serve-chat
# equivalent: uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Expected output:

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Open <http://127.0.0.1:8000>. Without a checkpoint you get demo mode.
Serve your trained SLM:

```bash
MODEL_CHECKPOINT=checkpoints/last.pt \
TOKENIZER_PATH=checkpoints/tokenizer.json \
uvicorn server.app:app --host 127.0.0.1 --port 8000
```

`curl 127.0.0.1:8000/health` should now say `"mode": "checkpoint"`.

### Option B — zero dependencies (stdlib fallback)

```bash
python3 -m server.app --port 8000        # or: python3 server/app.py
```

Same endpoints and GUI, no FastAPI required. Fine for a laptop;
uvicorn is the steadier long-running choice.

### Option C — Docker (your machine or your VPS)

```bash
make docker-build
make docker-run
# equivalent:
docker build -f server/Dockerfile -t lmfs-chat .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/checkpoints:/models:ro" lmfs-chat
# or: docker compose -f server/docker-compose.yml up --build
```

CPU image, non-root user, `/health` healthcheck. Mount `last.pt` +
`tokenizer.json` at `/models`; with nothing mounted it starts in demo
mode and says so in the logs.

## Reach it from your own devices (privately)

| Way | How | Exposure |
|---|---|---|
| Same machine | bind `127.0.0.1` (default) | none |
| Home LAN | `--host 0.0.0.0`, open `http://<lan-ip>:8000` | your LAN only; set `API_KEY` |
| Tailscale | bind the Tailscale IP or `0.0.0.0` + tailnet ACLs | your devices, anywhere, encrypted |
| WireGuard | bind the WG interface address | your devices, anywhere, encrypted |
| Own VPS | Docker/systemd + Caddy or nginx on your domain | public unless firewalled/VPN-only — see checklist |

Recommended: **Tailscale or WireGuard**. Your phone and laptop reach
the GUI from anywhere, nothing is exposed to the internet, and no
third party sees prompts. LAN-only mode is just `--host 0.0.0.0` on a
trusted home network plus an `API_KEY`.

## GUI tour

- **Message bubbles** with markdown-lite rendering (code blocks, inline
  code, bold), **copy button** per message, **streaming typewriter**
  over SSE — tokens appear as your SLM produces them.
- **Controls**: temperature, top-p, max-tokens sliders, editable
  system prompt. These map 1:1 to the `/chat` parameters.
- **Header** shows model id, mode (demo/checkpoint), device, and
  checkpoint filename from `/health`; demo mode adds a banner. The
  footer states the privacy contract: prompts never leave this server.
- **Dark/light** toggle (remembered), **clear chat**, suggestion
  chips, **token counter** estimate (~4 chars/token), Enter to send,
  Shift+Enter for newline, mobile-responsive.
- History lives in browser memory and is resent each turn — the
  server is stateless and stores no conversations.

## API reference

| Method & path | Purpose |
|---|---|
| `GET /` | Chat GUI |
| `GET /health` | `{status, model, mode, demo, device, checkpoint}` |
| `GET /model` | What is loaded: `{id, mode, device, checkpoint, private, external_apis}` |
| `POST /chat` | `{message}` or `{messages}` → `{reply, model, mode, usage}` |
| `POST /chat/stream` | Same body → SSE chunks `{"delta": "…", "done": false}` |
| `GET /metrics` | In-process counters (JSON; no prompt contents) |

```bash
curl 127.0.0.1:8000/health
curl 127.0.0.1:8000/model

# One-shot chat
curl -X POST 127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "What is attention?", "temperature": 0.7,
       "system_prompt": "Be brief.", "max_tokens": 128}'

# Multi-turn: send the history you keep client-side
curl -X POST 127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "Explain RoPE."}]}'

# Streaming (Server-Sent Events)
curl -N -X POST 127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "Count to five."}'
# data: {"delta": "One", "done": false}
# data: {"delta": "", "done": true}
```

From your own Python code — plain HTTP to your own server, no SDKs:

```python
import json, urllib.request

def chat(message: str) -> str:
    req = urllib.request.Request(
        "http://127.0.0.1:8000/chat",
        data=json.dumps({"message": message, "temperature": 0.7}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as res:
        return json.load(res)["reply"]

print(chat("Explain RoPE in one line."))
```

If `API_KEY` is set, add header `Authorization: Bearer <key>` (or
`X-Api-Key: <key>`).

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `MODEL_CHECKPOINT` | — (demo) | Path to `.pt` checkpoint from `lmfs.train` |
| `TOKENIZER_PATH` | — | Path to `tokenizer.json` (required with a checkpoint) |
| `MODEL_DEVICE` | auto | `cpu` (the SLM default), `cuda`, or `mps` |
| `MODEL_ID` | `lmfs-chat` | Id reported by `/model` |
| `API_KEY` | — (open) | Optional owner password/key for `/chat*` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client-IP sliding window |
| `CORS_ORIGINS` | — (same-origin) | Only if your own separate frontend calls in |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address (`server/.env.example`) |

The chat template is the SFT template from `src/lmfs/sft.py`
(`<|system|>…<|user|>…<|assistant|>`), so a model fine-tuned with this
repo is served in exactly the format it was trained on. Sampling:
temperature (0 = greedy), top-p nucleus, max tokens, stop on
`<|endoftext|>`, newest context kept when history exceeds the window.

## Deploy on your own server

Costs for each private option: [16 · Deployment
costs](16-deployment-costs.md).

| Target | How |
|---|---|
| Your Mac / home server | `make serve-chat` + Tailscale/WireGuard |
| Raspberry Pi / mini-PC | Docker or stdlib fallback; tiny model, or 350M INT4 (slow) |
| Own VPS (e.g. Hetzner) | Docker Compose, or systemd + Caddy/nginx below |
| Air-gapped box | Copy repo + checkpoint, stdlib fallback, LAN only |

Checkpoints are **not** in git. Copy `last.pt` + `tokenizer.json` to
the server yourself (scp, USB, your own storage) and mount them
read-only at `/models` in Docker.

### systemd + Caddy sketch (your VPS)

```bash
sudo useradd --system --home /opt/language-models-from-scratch lmfs
# clone/copy the repo there, create .venv, pip install both
# requirements files, copy server/.env.example to server/.env
sudo cp deploy/systemd/lmfs-chat.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now lmfs-chat
curl 127.0.0.1:8000/health
# Access privately via Tailscale/WireGuard (recommended), or put
# Caddy (deploy/Caddyfile) / nginx (deploy/nginx.conf) in front of
# your own domain for HTTPS.
```

## Security & privacy checklist

- [ ] **Bind privately first**: `127.0.0.1`, LAN, or VPN interface.
      `0.0.0.0` on a public VPS means the internet can knock.
- [ ] **Set `API_KEY`** whenever anyone else shares the network; it is
      your owner password for `/chat*`. The GUI page itself is static
      — network privacy is the real perimeter.
- [ ] **HTTPS** if it ever crosses the public internet (Caddy/nginx
      examples in `deploy/`); on Tailscale/WireGuard the tunnel
      already encrypts.
- [ ] **Firewall** the port to LAN/VPN sources on a VPS.
- [ ] **Rate limits** on (default 60/min/IP); body-size limit at your
      proxy (`client_max_body_size` in the nginx example).
- [ ] **Non-root container**, read-only checkpoint mount, secrets in
      env only — never in the image or git.
- [ ] **No logging of prompts** by default; `/metrics` is counters
      only. Keep it that way, or disclose it to your users.
- [ ] **Prompt injection**: model output is untrusted text. The GUI
      escapes HTML before markdown-lite rendering; never put secrets
      in the system prompt.

## Scaling notes (still private)

This server generates **one request at a time per process** (a lock
around the model) — right-sized for a personal SLM on CPU. If your
household/team outgrows it: run more processes/replicas of the same
image on your own hardware behind your proxy (stateless design),
quantize to INT4 (`src/lmfs/quantize.py`) before buying hardware, and
cache the system-prompt KV prefix if every request shares one. The
answer is never "send prompts to someone else's API" — that would
break the point of this project.

## Troubleshooting

| Symptom | Fix |
|---|---|
| GUI says demo mode | `MODEL_CHECKPOINT` unset or file missing — check `/health`, mount at `/models` |
| `FileNotFoundError: MODEL_CHECKPOINT` | Path is relative to the working directory; use absolute paths |
| Replies are gibberish | Tokenizer/checkpoint mismatch — serve the tokenizer the model trained with |
| Streaming arrives all at once | Proxy buffering: `proxy_buffering off` (nginx example) |
| 401 on `/chat` | `API_KEY` is set; send `Authorization: Bearer …` |
| 429 responses | Raise `RATE_LIMIT_PER_MINUTE` |
| Slow on Pi/mini-PC | Tiny model, INT4 weights, shorter `max_tokens`, fewer context tokens |
| Port already in use | `PORT=8001 make serve-chat` |

Next: [16 · Deployment costs](16-deployment-costs.md) — what each
private option costs per month.
