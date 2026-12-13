"""Private chat server + GUI for your own SLM checkpoint. No external APIs.

Everything runs on your machine: the model is a local checkpoint
(tiny / 350M class, CPU-feasible), prompts never leave this server,
there is no telemetry, and the GUI has no external dependencies, so it
works offline and air-gapped.

Run (recommended, FastAPI + uvicorn):

    pip install -r server/requirements-server.txt
    MODEL_CHECKPOINT=checkpoints/last.pt \
    TOKENIZER_PATH=checkpoints/tokenizer.json \
    uvicorn server.app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 for the GUI. Bind to 127.0.0.1 (default in
the Makefile) for private use, or to your LAN / Tailscale / WireGuard
address to reach it from your own devices. With no MODEL_CHECKPOINT
set, the server runs in clearly-labelled demo mode so the stack can be
verified before training finishes.

Endpoints (this project's own plain format):
    GET  /              chat GUI (static, offline-capable)
    GET  /health        status, mode (demo/checkpoint), device
    GET  /model         what is loaded on this private server
    POST /chat          {message|messages, ...} -> {reply, usage}
    POST /chat/stream   same body -> SSE chunks {"delta": ..., "done": ...}
    GET  /metrics       in-process counters (JSON, no prompt contents)

Environment: MODEL_CHECKPOINT, TOKENIZER_PATH, MODEL_DEVICE, MODEL_ID,
API_KEY (optional password/key for the owner's own access),
RATE_LIMIT_PER_MINUTE (default 60), CORS_ORIGINS, HOST, PORT.

If FastAPI is not installed, ``python3 -m server.app`` falls back to a
stdlib HTTP server exposing the same endpoints. See
docs/15-deploy-chat-server.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from server.engine import (ChatEngine, Metrics, RateLimiter, chat_payload,
                               clamp_sampling, engine_from_env,
                               format_messages, health_payload, model_payload,
                               stream_chunk_payload)
except ImportError:  # running as a loose script inside server/
    from engine import (ChatEngine, Metrics, RateLimiter, chat_payload,  # type: ignore
                        clamp_sampling, engine_from_env, format_messages,
                        health_payload, model_payload, stream_chunk_payload)

STATIC_DIR = _HERE / "static"
API_KEY = os.environ.get("API_KEY") or None
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
# Private-first default: same-origin only. Set CORS_ORIGINS only if your
# own separate frontend must call this server.
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]

engine: ChatEngine = engine_from_env()
metrics = Metrics()
limiter = RateLimiter(RATE_LIMIT)


def _messages_from_body(body: dict) -> tuple[list[dict], str | None]:
    """Accept {messages: [{role, content}]} or simple {message: "..."}."""
    system = body.get("system") or body.get("system_prompt")
    messages = body.get("messages")
    if not messages:
        message = body.get("message") or body.get("prompt") or ""
        history = body.get("history") or []
        messages = list(history) + [{"role": "user", "content": str(message)}]
    return messages, system


def _params(body: dict) -> dict:
    return clamp_sampling(body.get("temperature"), body.get("top_p"),
                          body.get("max_tokens") or body.get("max_new_tokens"))


def _chat(body: dict) -> dict:
    messages, system = _messages_from_body(body)
    text, prompt_tokens, completion_tokens = engine.generate(
        messages, system, **_params(body))
    metrics.record_chat(prompt_tokens, completion_tokens)
    return chat_payload(engine.model_id, text, prompt_tokens,
                        completion_tokens, mode=engine.mode)


def _stream_events(body: dict):
    """Yield SSE lines for POST /chat/stream."""
    messages, system = _messages_from_body(body)
    prompt_tokens = engine.count_tokens(format_messages(messages, system))
    pieces = []
    for piece in engine.stream(messages, system, **_params(body)):
        pieces.append(piece)
        yield _sse(stream_chunk_payload(piece))
    metrics.record_chat(prompt_tokens, engine.count_tokens("".join(pieces)))
    yield _sse(stream_chunk_payload("", done=True))


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _authorized(headers) -> bool:
    """Optional owner password/key. Unset = rely on private network."""
    if not API_KEY:
        return True
    auth = headers.get("authorization", "") if hasattr(headers, "get") else ""
    key = headers.get("x-api-key", "") if hasattr(headers, "get") else ""
    return auth == f"Bearer {API_KEY}" or key == API_KEY


# ---------------------------------------------------------------------------
# FastAPI application (preferred)
# ---------------------------------------------------------------------------

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(
        title="lmfs private chat server", version="1.0.0",
        description="Private, self-hosted chat GUI for your own SLM "
                    "checkpoint. No external APIs; prompts never leave "
                    "this server. Author: Daniel Vázquez.")
    if CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware, allow_origins=CORS_ORIGINS,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "X-Api-Key"])

    @app.middleware("http")
    async def _count_and_guard(request: Request, call_next):
        metrics.requests_total += 1
        protected = request.url.path.startswith("/chat")
        if protected and not _authorized(request.headers):
            metrics.errors_total += 1
            return JSONResponse({"error": "invalid or missing API key"},
                                status_code=401)
        if protected and request.method == "POST":
            client = request.client.host if request.client else "unknown"
            if not limiter.allow(client):
                metrics.errors_total += 1
                return JSONResponse({"error": "rate limit exceeded"},
                                    status_code=429)
        return await call_next(request)

    @app.get("/")
    async def gui():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health():
        return health_payload(engine)

    @app.get("/model")
    async def model():
        return model_payload(engine)

    @app.get("/metrics")
    async def get_metrics():
        return metrics.snapshot()

    @app.post("/chat")
    async def chat(request: Request):
        return _chat(await request.json())

    @app.post("/chat/stream")
    async def chat_stream(request: Request):
        body = await request.json()
        return StreamingResponse(
            _stream_events(body), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - exercised only without FastAPI
    app = None
    HAS_FASTAPI = False


# ---------------------------------------------------------------------------
# Stdlib fallback (same endpoints, zero dependencies)
# ---------------------------------------------------------------------------

def run_stdlib(host: str, port: int) -> None:  # pragma: no cover - manual path
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    content_types = {".html": "text/html", ".css": "text/css",
                     ".js": "application/javascript"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, data: bytes, content_type="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, payload):
            self._send(code, json.dumps(payload).encode())

        def do_GET(self):
            metrics.requests_total += 1
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC_DIR / "index.html").read_bytes(),
                                  "text/html")
            if path.startswith("/static/"):
                file = STATIC_DIR / Path(path).name
                if file.is_file():
                    return self._send(200, file.read_bytes(),
                                      content_types.get(file.suffix, "text/plain"))
                return self._json(404, {"error": "not found"})
            if path == "/health":
                return self._json(200, health_payload(engine))
            if path == "/model":
                return self._json(200, model_payload(engine))
            if path == "/metrics":
                return self._json(200, metrics.snapshot())
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            metrics.requests_total += 1
            path = self.path.split("?")[0]
            if path not in ("/chat", "/chat/stream"):
                return self._json(404, {"error": "not found"})
            if not _authorized(self.headers):
                metrics.errors_total += 1
                return self._json(401, {"error": "invalid or missing API key"})
            if not limiter.allow(self.client_address[0]):
                metrics.errors_total += 1
                return self._json(429, {"error": "rate limit exceeded"})
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if path == "/chat":
                return self._json(200, _chat(body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for line in _stream_events(body):
                self.wfile.write(line.encode())
                self.wfile.flush()

    print(f"lmfs private chat (stdlib fallback, mode={engine.mode}) "
          f"on http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="lmfs private chat server (GUI + /chat API)")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                        help="bind address (default 127.0.0.1, private)")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--stdlib", action="store_true",
                        help="force the zero-dependency stdlib server")
    args = parser.parse_args()
    if HAS_FASTAPI and not args.stdlib:
        import uvicorn
        print(f"lmfs private chat (FastAPI, mode={engine.mode}) "
              f"on http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        if not HAS_FASTAPI:
            print("FastAPI not installed; using stdlib fallback. "
                  "For production: pip install -r server/requirements-server.txt")
        run_stdlib(args.host, args.port)


if __name__ == "__main__":
    main()
