"""Minimal self-hosted HTTP server. No third-party AI API is used.

Run after training:
    python server.py --checkpoint checkpoints/aura.pt --port 8000

POST /chat with JSON: {"messages": [{"role":"user","content":"Hello"}]}
GET  /health
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from aura.model import AuraGPT
from aura.tokenizer import ASSISTANT, USER, VOCAB_SIZE, decode, encode

MODEL = None
CONFIG = None
DEVICE = None


def load_model(path):
    global MODEL, CONFIG, DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    CONFIG = ckpt["config"]
    m = CONFIG["model"]
    MODEL = AuraGPT(VOCAB_SIZE, m["block_size"], m["n_layer"], m["n_head"], m["n_embd"], m["dropout"]).to(DEVICE)
    MODEL.load_state_dict(ckpt["model"])
    MODEL.eval()


def make_prompt(messages):
    ids = []
    for msg in messages:
        role = "assistant" if msg.get("role") in ("assistant", "model") else "user"
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        ids.append(ASSISTANT if role == "assistant" else USER)
        ids.extend(encode(" " + content + "\n"))
    ids.append(ASSISTANT)
    ids.extend(encode(" "))
    return ids


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS, GET")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "model_loaded": MODEL is not None})
        else:
            self._send(200, {"name": "Aura self-hosted LLM", "endpoint": "POST /chat"})

    def do_POST(self):
        if self.path != "/chat":
            self._send(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1_000_000:
                self._send(413, {"error": "Request too large"})
                return
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send(400, {"error": "messages must be a non-empty array"})
                return
            ids = make_prompt(messages)
            block = CONFIG["model"]["block_size"]
            x = torch.tensor([ids[-block:]], dtype=torch.long, device=DEVICE)
            g = CONFIG["generation"]
            with torch.no_grad():
                out = MODEL.generate(x, max_new_tokens=g["max_new_tokens"], temperature=g["temperature"], top_k=g["top_k"], repetition_penalty=g["repetition_penalty"])
            new = out[0].tolist()[len(x[0]):]
            answer = decode(new).split("\n", 1)[0].strip()
            if not answer:
                answer = "I don't have enough learned information to answer that yet."
            self._send(200, {"message": answer})
        except Exception as exc:
            print("request error:", exc)
            self._send(500, {"error": "Generation failed"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/aura.pt")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    load_model(args.checkpoint)
    print(f"Aura LLM running on http://{args.host}:{args.port} ({DEVICE})")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
