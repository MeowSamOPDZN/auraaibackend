import argparse
import json
from pathlib import Path

import torch

from aura.model import AuraGPT
from aura.tokenizer import ASSISTANT, USER, VOCAB_SIZE, decode, encode


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    m = cfg["model"]
    model = AuraGPT(VOCAB_SIZE, m["block_size"], m["n_layer"], m["n_head"], m["n_embd"], m["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def prompt_ids(history):
    ids = []
    for role, text in history:
        ids.append(USER if role == "user" else ASSISTANT)
        ids.extend(encode(" " + text + "\n"))
    ids.append(ASSISTANT)
    ids.extend(encode(" "))
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/aura.pt")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(args.checkpoint, device)
    gen = cfg["generation"]
    history = []
    print("Aura is ready. Type /exit to quit.")
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user == "/exit":
            break
        if not user:
            continue
        history.append(("user", user))
        ids = prompt_ids(history)
        x = torch.tensor([ids[-cfg["model"]["block_size"]:]], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=gen["max_new_tokens"], temperature=gen["temperature"], top_k=gen["top_k"], repetition_penalty=gen["repetition_penalty"])
        new = out[0].tolist()[len(x[0]):]
        answer = decode(new).split("\n<|user|>", 1)[0].strip()
        if not answer:
            answer = "I don't have enough learned information to answer that yet."
        print(f"Aura: {answer}")
        history.append(("assistant", answer))


if __name__ == "__main__":
    main()
