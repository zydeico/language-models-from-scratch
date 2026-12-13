"""Framework-independent chat engine for the lmfs chat server.

Intuition: the web framework is just the waiter. This module is the
kitchen: it owns the model, the tokenizer, the chat template, sampling,
and token-by-token streaming. FastAPI (server/app.py), the stdlib
fallback server, tests, and scripts can all call the same engine.

No torch or FastAPI import happens at module import time. That matters:
the GUI, health checks, and demo mode must work on a bare laptop, and
the test-suite must be able to import the pure helpers without a GPU
stack installed. Torch is imported lazily, only when a real checkpoint
is loaded.

Privacy: generation happens in this process, on this machine, from a
local checkpoint. No external API is called, no telemetry is sent,
and prompts never leave the server. Works offline / air-gapped.

Chat format: identical special tokens to src/lmfs/sft.py

    <|system|>{system}<|endoftext|><|user|>{user}<|endoftext|>
    <|assistant|>{assistant}<|endoftext|>

Multi-turn history repeats the user/assistant blocks and ends with an
open ``<|assistant|>`` marker, so a model SFT-trained with
``lmfs.sft.format_chat`` sees exactly the format it was trained on.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

# Make ``src/lmfs`` importable when running from the repo root, from
# server/, or inside Docker (where PYTHONPATH may already be set).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

SPECIAL_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>")
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
MODEL_ID = "lmfs-chat"


# ---------------------------------------------------------------------------
# Pure helpers (no torch, no FastAPI -- unit-tested in tests/test_server.py)
# ---------------------------------------------------------------------------

def format_messages(messages: list[dict], system_prompt: str | None = None) -> str:
    """Format role/content messages into the lmfs SFT chat template.

    ``messages`` is ``[{"role": "system"|"user"|"assistant",
    "content": str}, ...]``. A system message inside the list wins over
    the ``system_prompt`` argument; if neither is given, a short default
    is used so the template shape never changes.
    """
    system = system_prompt
    turns: list[tuple[str, str]] = []
    for msg in messages or []:
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if isinstance(content, list):  # tolerate content-parts form
            content = "".join(
                str(part.get("text", "")) for part in content
                if isinstance(part, dict) and part.get("type") in (None, "text")
            )
        content = str(content).strip()
        if not content:
            continue
        if role == "system":
            if system is None:
                system = content
        elif role in ("user", "assistant"):
            turns.append((role, content))
        # Unknown roles are ignored rather than crashing the request.
    if system is None:
        system = DEFAULT_SYSTEM_PROMPT
    parts = [f"<|system|>{system.strip()}<|endoftext|>"]
    for role, content in turns:
        parts.append(f"<|{role}|>{content}<|endoftext|>")
    parts.append("<|assistant|>")
    return "".join(parts)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for counters and metrics.

    Deliberately dependency-free: the GUI shows the same estimate, and
    exact counts come from the tokenizer when a checkpoint is loaded.
    """
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def clamp_sampling(temperature=None, top_p=None, max_tokens=None) -> dict:
    """Validate/clamp sampling parameters to sane production bounds."""
    def _f(value, default, lo, hi):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return min(hi, max(lo, value))

    def _i(value, default, lo, hi):
        try:
            value = int(value)
        except (TypeError, ValueError):
            return default
        return min(hi, max(lo, value))

    return {
        "temperature": _f(temperature, 0.8, 0.0, 2.0),
        "top_p": _f(top_p, 0.95, 0.01, 1.0),
        "max_tokens": _i(max_tokens, 256, 1, 4096),
    }


def clean_completion(text: str) -> str:
    """Strip template markers a small model may echo back."""
    for token in SPECIAL_TOKENS:
        text = text.split(token)[0] if token == "<|endoftext|>" else text.replace(token, "")
    return text.strip()


class RateLimiter:
    """Simple in-memory sliding-window limiter, keyed by client id.

    Good enough for a single-process deployment. Behind multiple
    replicas, enforce limits at the reverse proxy / API gateway instead
    (see docs/15-deploy-chat-server.md, Security checklist).
    """

    def __init__(self, limit_per_minute: int = 60):
        self.limit = max(1, int(limit_per_minute))
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            window = self._hits[key]
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= self.limit:
                return False
            window.append(now)
            return True


@dataclass
class Metrics:
    """Tiny in-process counters exposed at GET /metrics (JSON)."""

    requests_total: int = 0
    chat_requests_total: int = 0
    errors_total: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    started_at: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_chat(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.chat_requests_total += 1
            self.prompt_tokens_total += int(prompt_tokens)
            self.completion_tokens_total += int(completion_tokens)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "requests_total": self.requests_total,
                "chat_requests_total": self.chat_requests_total,
                "errors_total": self.errors_total,
                "prompt_tokens_total": self.prompt_tokens_total,
                "completion_tokens_total": self.completion_tokens_total,
                "uptime_seconds": round(time.time() - self.started_at, 1),
            }


def health_payload(engine: "ChatEngine") -> dict:
    """Shape of GET /health. Pure given an engine-like object."""
    return {
        "status": "ok",
        "model": engine.model_id,
        "mode": engine.mode,  # "checkpoint" or "demo"
        "demo": engine.mode == "demo",
        "device": engine.device,
        "checkpoint": engine.checkpoint_name,
        "author": "Daniel Vázquez",
    }


def model_payload(engine: "ChatEngine") -> dict:
    """GET /model body: what is loaded on this private server."""
    return {
        "id": engine.model_id,
        "mode": engine.mode,
        "device": engine.device,
        "checkpoint": engine.checkpoint_name,
        "private": True,
        "external_apis": False,
    }


def chat_payload(model_id: str, text: str, prompt_tokens: int,
                 completion_tokens: int, mode: str = "checkpoint") -> dict:
    """POST /chat response body (this project's own plain format)."""
    return {
        "reply": text,
        "model": model_id,
        "mode": mode,
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
    }


def stream_chunk_payload(delta: str, done: bool = False) -> dict:
    """One POST /chat/stream SSE chunk: {"delta": "...", "done": bool}."""
    return {"delta": delta, "done": done}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ChatEngine:
    """Loads a checkpoint if configured, otherwise runs in demo mode.

    Environment:
      MODEL_CHECKPOINT  path to a .pt checkpoint from lmfs.train
      TOKENIZER_PATH    path to tokenizer.json from lmfs.tokenizer
      MODEL_DEVICE      cpu | cuda | mps (default: auto-detect)
      MODEL_ID          id reported by /model (default lmfs-chat)

    Demo mode is explicit, never silent: /health reports
    ``"mode": "demo"`` and the GUI shows a banner. Demo replies echo
    the prompt with an explanation, so the full stack (GUI, streaming,
    API) can be verified before any training run finishes.
    """

    def __init__(self, checkpoint: str | None = None,
                 tokenizer_path: str | None = None,
                 device: str | None = None,
                 model_id: str | None = None):
        self.checkpoint = checkpoint or os.environ.get("MODEL_CHECKPOINT") or None
        self.tokenizer_path = tokenizer_path or os.environ.get("TOKENIZER_PATH") or None
        self.model_id = model_id or os.environ.get("MODEL_ID") or MODEL_ID
        self.created_at = time.time()
        self.device = "cpu"
        self.mode = "demo"
        self.model = None
        self.tokenizer = None
        self._lock = threading.Lock()  # one generation at a time per process
        if self.checkpoint:
            self._load_checkpoint(device or os.environ.get("MODEL_DEVICE"))

    @property
    def checkpoint_name(self) -> str | None:
        return Path(self.checkpoint).name if self.checkpoint else None

    # -- loading ----------------------------------------------------------
    def _load_checkpoint(self, device: str | None) -> None:
        import torch  # lazy: demo mode and tests need no torch

        from lmfs.config import ModelConfig
        from lmfs.model import LanguageModel
        from lmfs.tokenizer import BPETokenizer

        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(
                f"MODEL_CHECKPOINT={self.checkpoint!r} does not exist. "
                "Train first (examples/quickstart.py) or unset it for demo mode.")
        if self.tokenizer_path and not Path(self.tokenizer_path).is_file():
            raise FileNotFoundError(
                f"TOKENIZER_PATH={self.tokenizer_path!r} does not exist.")
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
            else "cpu")
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["model_config"])
        model = LanguageModel(cfg)
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        self.model = model
        self.tokenizer = (BPETokenizer.load(self.tokenizer_path)
                          if self.tokenizer_path else None)
        self.mode = "checkpoint"

    # -- tokenization -----------------------------------------------------
    def encode_prompt(self, prompt: str) -> list[int]:
        """Encode honoring special tokens as single ids.

        lmfs.tokenizer splits on word boundaries, so template markers
        are carved out first and inserted as their vocab ids; the text
        between them goes through the normal BPE encoder.
        """
        tok = self.tokenizer
        pattern = "(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")"
        ids: list[int] = []
        for chunk in re.split(pattern, prompt):
            if not chunk:
                continue
            if chunk in SPECIAL_TOKENS and chunk in tok.vocab:
                ids.append(tok.vocab[chunk])
            else:
                ids.extend(tok.encode(chunk))
        return ids

    def count_tokens(self, text: str) -> int:
        if self.tokenizer is not None:
            try:
                return len(self.encode_prompt(text))
            except Exception:
                pass
        return estimate_tokens(text)

    # -- generation -------------------------------------------------------
    def generate(self, messages: list[dict], system_prompt: str | None = None,
                 temperature: float = 0.8, top_p: float = 0.95,
                 max_tokens: int = 256) -> tuple[str, int, int]:
        """Return (text, prompt_tokens, completion_tokens)."""
        prompt = format_messages(messages, system_prompt)
        pieces = list(self.stream(messages, system_prompt, temperature,
                                  top_p, max_tokens))
        text = clean_completion("".join(pieces))
        return text, self.count_tokens(prompt), max(1, self.count_tokens(text)) if text else 0

    def stream(self, messages: list[dict], system_prompt: str | None = None,
               temperature: float = 0.8, top_p: float = 0.95,
               max_tokens: int = 256) -> Iterator[str]:
        """Yield completion text pieces as they are produced."""
        params = clamp_sampling(temperature, top_p, max_tokens)
        if self.mode == "demo" or self.model is None:
            yield from self._demo_stream(messages)
            return
        yield from self._model_stream(messages, system_prompt, params)

    def _demo_stream(self, messages: list[dict]) -> Iterator[str]:
        last_user = ""
        for msg in reversed(messages or []):
            if str(msg.get("role", "")).lower() == "user":
                content = msg.get("content", "")
                last_user = content if isinstance(content, str) else str(content)
                break
        reply = (
            "Demo mode: no checkpoint is loaded, so I cannot really answer yet. "
            f"You said: \"{last_user.strip()[:200]}\". "
            "Train a model (python3 examples/quickstart.py), then restart the "
            "server with MODEL_CHECKPOINT and TOKENIZER_PATH set — this same "
            "GUI and API will serve your model. See docs/15-deploy-chat-server.md."
        )
        # Word-by-word so streaming, the typewriter UI, and SSE clients
        # are all exercised exactly as with a real checkpoint.
        for word in reply.split(" "):
            yield word + " "
            time.sleep(0.01)

    def _model_stream(self, messages, system_prompt, params) -> Iterator[str]:
        import torch
        import torch.nn.functional as F

        prompt = format_messages(messages, system_prompt)
        ids = self.encode_prompt(prompt)
        if not ids:
            ids = [self.tokenizer.vocab.get("<|endoftext|>", 0)]
        # Keep the newest context that fits the model's window.
        max_len = getattr(self.model.cfg, "max_seq_len", 4096)
        ids = ids[-max(16, max_len - params["max_tokens"]):]
        eos_id = self.tokenizer.vocab.get("<|endoftext|>")
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        produced: list[int] = []
        emitted = ""
        with self._lock, torch.no_grad():
            caches = None
            for _ in range(params["max_tokens"]):
                step = idx if caches is None else idx[:, -1:]
                logits, _, caches = self.model(step, kv_caches=caches)
                logits = logits[:, -1].float()
                nxt = self._sample(logits, params, F, torch)
                token_id = int(nxt.item())
                if eos_id is not None and token_id == eos_id:
                    break
                produced.append(token_id)
                idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
                text = self.tokenizer.decode(produced)
                # BPE pieces can revise the tail; only emit the stable
                # prefix so clients never see text being taken back.
                if text.startswith(emitted) and len(text) > len(emitted):
                    delta = text[len(emitted):]
                    if any(t in delta for t in SPECIAL_TOKENS):
                        break
                    emitted = text
                    yield delta
        tail = clean_completion(self.tokenizer.decode(produced))
        if tail.startswith(emitted.strip()) and len(tail) > len(emitted.strip()):
            yield tail[len(emitted.strip()):]

    @staticmethod
    def _sample(logits, params, F, torch):
        """Temperature + nucleus (top-p) sampling; greedy at temperature 0."""
        if params["temperature"] <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / params["temperature"]
        if params["top_p"] < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            remove = cumulative - probs > params["top_p"]
            sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
            logits = torch.full_like(logits, -float("inf")).scatter(
                -1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1)


def engine_from_env() -> ChatEngine:
    return ChatEngine()
