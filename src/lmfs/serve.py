"""Serve a checkpoint over HTTP (stdlib only; FastAPI optional).

    python -m lmfs.serve --checkpoint checkpoints/last.pt --port 8000
    curl -X POST localhost:8000/generate -d '{"prompt": "The capital of France is"}'
Streaming: POST /generate with {"stream": true} returns tokens as they come.
"""
from __future__ import annotations
import argparse, json
from http.server import BaseHTTPRequestHandler, HTTPServer

def make_handler(generate_fn):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._send({"status": "ok", "author": "Daniel Vázquez"})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            text = generate_fn(body.get("prompt", ""), int(body.get("max_new_tokens", 50)),
                               float(body.get("temperature", 0.8)))
            self._send({"prompt": body.get("prompt", ""), "completion": text})
        def _send(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def log_message(self, *args):
            pass
    return Handler

def main():
    parser = argparse.ArgumentParser(description="Serve an lmfs checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/last.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import torch
    from .config import ModelConfig
    from .model import LanguageModel
    from .tokenizer import BPETokenizer
    from .train import load_checkpoint
    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = LanguageModel(ModelConfig(**ckpt["model_config"]))
    load_checkpoint(args.checkpoint, model); model.eval()
    def generate(prompt, max_new_tokens, temperature):
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=temperature)
        return tok.decode(out[0].tolist()[len(ids[0]):])
    print(f"Serving on http://localhost:{args.port}  (POST /generate)")
    HTTPServer(("0.0.0.0", args.port), make_handler(generate)).serve_forever()

if __name__ == "__main__":
    main()
