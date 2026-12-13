# 16 · Private deployment: where to run it, what it costs

> **All prices are approximate estimates as of December 2026**, in USD,
> rounded to ranges on purpose. Verify current pricing before
> committing; treat every number as order-of-magnitude planning.

This chapter covers **private options only**: your own hardware, your
own VPS, your own network. The model is your SLM (tiny / 350M class,
CPU-feasible), prompts never leave your server, and nothing here
involves sending data to a third-party inference service. That is the
point of the project.

Intuition: serving cost is rent for memory and uptime. The SLM must
*fit* (weights + KV cache) in RAM; after that you pay for the hours
the machine stays awake — or nothing, if it is a machine you already
own.

## What the SLM needs

| Model | Weights | Serving RAM (practical) | Hardware class |
|---|---|---|---|
| Tiny (this repo) | ~2 MB | < 1 GB | Raspberry Pi, any laptop, cheapest VPS |
| SLM 350M bf16 | ~700 MB | 2–4 GB | Mac, mini-PC, 4 GB VPS |
| SLM 350M INT8 | ~350 MB | 1.5–3 GB | same, faster |
| SLM 350M INT4 | ~200 MB | 1–2 GB | Pi 5 / mini-PC / 2 GB VPS |

KV cache adds on top: the 350M preset uses 24,576 bytes/token in
bf16, so a 4k context ≈ 100 MB per conversation. Budget headroom,
not just weights (docs/03-architecture.md). No GPU is required at
this size; a GPU you already own (Apple Silicon MPS, a desktop card)
just makes decode faster.

## Private options compared (estimates, Dec 2026)

### Your own hardware — cheapest, most private

| Option | Approx. cost | Notes |
|---|---|---|
| Your Mac (M1–M3, 8 GB+) | ~$0–10/mo electricity | MPS or CPU; reach it via Tailscale. Sleeps = downtime, unless set to wake |
| Home server / mini-PC (N100-class) | hardware ~$150–300 once, ~$3–10/mo power | Always-on, silent, ideal 350M host |
| Raspberry Pi 5 (8 GB) | hardware ~$80–120 once, ~$1–3/mo power | Tiny model comfortably; 350M INT4 slowly (~2–6 tok/s) |
| Old laptop/desktop you own | ~$5–20/mo power | Free hardware beats every cloud; check idle draw |
| Desktop with GPU you own | ~$10–40/mo power | Fastest private option; noise/heat are yours |

Access pattern for all of these: **LAN-only** at home, plus
**Tailscale or WireGuard** to reach the GUI from your phone/laptop
anywhere. Nothing is exposed to the internet and no third party sees
prompts. Tailscale's personal tier is free for a handful of devices;
WireGuard is free and self-hosted end to end.

### Your own VPS — always-on, still yours

A VPS is a rented computer, but *you* run the stack: your Docker
image, your checkpoint, your keys. Prompts go to your server, not to
an inference provider.

| Provider shape | Approx. cost | Notes |
|---|---|---|
| Hetzner Cloud CX/CPX (2–4 vCPU, 4–8 GB) | ~$5–15/mo | Best price/performance; Docker or systemd configs in `deploy/` |
| Hetzner dedicated / server auction | ~$40–90/mo | Many cores = faster CPU decode; overkill for one SLM |
| Generic VPS (DigitalOcean, Linode, Vultr, OVH…) | ~$12–48/mo | Same shapes, usually pricier than Hetzner |
| Smallest VPS tiers (1–2 GB) | ~$4–8/mo | Tiny model, or 350M INT4 with care |

On a VPS, keep it private: firewall port 8000 to your Tailscale/
WireGuard interface, or bind localhost and tunnel. If you put your
own domain + Caddy/nginx in front, set `API_KEY` and treat it as
public-facing (docs/15 checklist).

## Recommended setup by situation

| Situation | Recommended | Approx. monthly |
|---|---|---|
| Just you, at home | Your Mac/laptop, `make serve-chat`, LAN | $0 |
| You + phone, anywhere | Home mini-PC/Mac + Tailscale | $0–10 power |
| Always-on, share with family/team | Hetzner CPU VPS + Docker + VPN-only access | $5–15 |
| Air-gapped / offline | Pi or mini-PC, LAN only, stdlib fallback | $1–10 power |
| Fastest decode, still private | Desktop/Mac you own with GPU/MPS | $10–40 power |

## Cost per 1,000 requests (rough math)

Assumptions: ~500 output tokens/request, one request at a time (this
server's design), 350M SLM.

| Setup | Decode speed (est.) | Time / 1k req | Marginal cost / 1k req |
|---|---|---|---|
| 350M bf16, 4-vCPU VPS ($10/mo) | ~15–30 tok/s | ~5–9 hrs decode | ~$0.07–0.13 at full utilization |
| 350M INT4, mini-PC at home | ~10–25 tok/s | ~6–14 hrs | ~$0.02–0.06 electricity |
| 350M INT4, Raspberry Pi 5 | ~2–6 tok/s | ~23–70 hrs | ~$0.05–0.15 electricity |
| Tiny model, anywhere | 50+ tok/s | ~3 hrs | ~$0 |

Reality check: at personal volume you pay for uptime, not tokens. A
$10/mo VPS answering 100 requests a day costs ~$3.30 per 1k requests;
the same VPS saturated costs cents. A home machine you already own
costs ~$0 either way. **Utilization is the biggest cost lever, and
privacy is free at every row of this table.**

## When is CPU enough?

- Tiny and 350M: **yes** — 15–30 tok/s on a modest VPS/mini-PC feels
  like typing, and the deployment costs less than lunch.
- Raspberry Pi: tiny yes; 350M INT4 usable for patient personal use.
- If decode feels slow, quantize first (INT8/INT4,
  `src/lmfs/quantize.py`), shorten `max_tokens`/context, then
  consider hardware you own with a GPU. The fix is never to ship
  prompts elsewhere.

## Free and cheap tiers (private edition)

- **Hardware you own + Tailscale/WireGuard** is the true $0 option.
- **Demo mode** proves the stack on any machine before training.
- **Smallest VPS tiers** (~$4–8/mo) run the tiny model or 350M INT4.
- **Electricity math**: a 10 W mini-PC running 24/7 uses ~7 kWh/mo —
  about $1–3 at typical residential rates. A 100 W desktop is ~10×
  that; measure idle draw before dedicating old hardware.

## Decision tree

```text
Only you, mostly at home?
└─ Your Mac/laptop, LAN-only. $0.
Need it from your phone / away from home?
└─ Same machine + Tailscale or WireGuard. $0–10/mo power.
Want always-on without home hardware awake?
└─ Own VPS (Hetzner-class, $5–15/mo) + Docker + VPN-only access.
Want it offline / air-gapped?
└─ Pi or mini-PC on LAN, stdlib fallback. $1–10/mo power.
```

Deploy mechanics: [15 · Private chat server](15-deploy-chat-server.md).
Prices are December 2026 estimates — verify before you commit.
