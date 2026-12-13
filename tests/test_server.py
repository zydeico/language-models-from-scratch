"""Chat server tests: pure helpers always run; FastAPI/torch paths skip.

The engine is framework-independent on purpose, so formatting, sampling
clamps, rate limiting, metrics, and the plain /chat payload shapes are
testable on a machine with neither torch nor FastAPI installed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from server.engine import (ChatEngine, Metrics, RateLimiter, chat_payload,
                           clamp_sampling, clean_completion, estimate_tokens,
                           format_messages, health_payload, model_payload,
                           stream_chunk_payload)


def test_format_messages_matches_sft_template():
    prompt = format_messages(
        [{"role": "user", "content": "Hello"}],
        system_prompt="Be brief.")
    assert prompt == ("<|system|>Be brief.<|endoftext|>"
                      "<|user|>Hello<|endoftext|><|assistant|>")


def test_format_messages_history_and_system_in_list():
    prompt = format_messages([
        {"role": "system", "content": "You are lmfs."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Again?"},
    ])
    assert prompt.startswith("<|system|>You are lmfs.<|endoftext|>")
    assert "<|assistant|>Hello!<|endoftext|>" in prompt
    assert prompt.endswith("<|user|>Again?<|endoftext|><|assistant|>")


def test_format_messages_defaults_and_content_parts():
    prompt = format_messages([
        {"role": "user",
         "content": [{"type": "text", "text": "parts work"}]}])
    assert "helpful assistant" in prompt
    assert "<|user|>parts work<|endoftext|>" in prompt


def test_clamp_sampling_bounds():
    params = clamp_sampling(temperature=99, top_p=0, max_tokens=10**9)
    assert params == {"temperature": 2.0, "top_p": 0.01, "max_tokens": 4096}
    assert clamp_sampling()["max_tokens"] == 256
    assert clamp_sampling(temperature="hot")["temperature"] == 0.8


def test_estimate_and_clean():
    assert estimate_tokens("") == 0
    assert estimate_tokens("x" * 40) == 10
    assert clean_completion("answer<|endoftext|>junk") == "answer"


def test_rate_limiter_window():
    limiter = RateLimiter(limit_per_minute=2)
    assert limiter.allow("a", now=1000.0)
    assert limiter.allow("a", now=1001.0)
    assert not limiter.allow("a", now=1002.0)
    assert limiter.allow("b", now=1002.0)       # per-client
    assert limiter.allow("a", now=1061.0)       # window slides


def test_metrics_snapshot():
    metrics = Metrics()
    metrics.record_chat(10, 5)
    snap = metrics.snapshot()
    assert snap["chat_requests_total"] == 1
    assert snap["prompt_tokens_total"] == 10
    assert snap["completion_tokens_total"] == 5


def test_demo_engine_health_and_generation():
    engine = ChatEngine(checkpoint=None, tokenizer_path=None)
    # Env may point at a real checkpoint in some dev setups; only assert
    # demo behavior when no checkpoint is configured.
    if os.environ.get("MODEL_CHECKPOINT"):
        return
    assert engine.mode == "demo"
    health = health_payload(engine)
    assert health["status"] == "ok" and health["demo"] is True
    model = model_payload(engine)
    assert model["id"] == engine.model_id
    assert model["private"] is True and model["external_apis"] is False
    text, prompt_tokens, completion_tokens = engine.generate(
        [{"role": "user", "content": "hello model"}])
    assert "Demo mode" in text and "hello model" in text
    assert prompt_tokens > 0 and completion_tokens > 0
    pieces = list(engine.stream([{"role": "user", "content": "hi"}]))
    assert len(pieces) > 3  # word-by-word streaming


def test_chat_payload_shapes():
    payload = chat_payload("lmfs-chat", "hi there", 3, 2, mode="demo")
    assert payload["reply"] == "hi there"
    assert payload["mode"] == "demo"
    assert payload["usage"]["total_tokens"] == 5
    assert stream_chunk_payload("hi") == {"delta": "hi", "done": False}
    assert stream_chunk_payload("", done=True) == {"delta": "", "done": True}


def test_fastapi_app_if_installed():
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return  # stdlib fallback covers bare installs; nothing to assert
    os.environ.pop("API_KEY", None)
    from server.app import app
    if app is None:
        return
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model").json()["private"] is True
    assert client.get("/").status_code == 200
    res = client.post("/chat", json={"message": "hello", "max_tokens": 32})
    assert res.status_code == 200
    assert res.json()["reply"]
    with client.stream("POST", "/chat/stream", json={
            "message": "hello", "max_tokens": 32}) as stream:
        body = "".join(stream.iter_text())
    assert '"delta"' in body and '"done": true' in body
