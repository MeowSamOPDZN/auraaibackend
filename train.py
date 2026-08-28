import argparse
import json
import math
import os
import random
from pathlib import Path

import torch

from aura.model import AuraGPT, count_parameters
from aura.tokenizer import VOCAB_SIZE, encode


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_stream(text):
    ids = encode(text, add_bos=True, add_eos=True)
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data, block_size, batch_size, device):
    max_start = len(data) - block_size - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


def estimate_loss(model, train_data, val_data, cfg, device):
    model.eval()
    out = {}
    with torch.no_grad():
        for name, data in [("train", train_data), ("val", val_data)]:
            losses = []
            for _ in range(cfg["training"]["eval_steps"]):
                x, y = get_batch(data, cfg["model"]["block_size"], cfg["training"]["batch_size"], device)
                _, loss = model(x, y)
                losses.append(loss.item())
            out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser(description="Train AuraGPT from scratch on a local text corpus.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--out", default="checkpoints/aura.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["training"]["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    text = Path(args.data).read_text(encoding="utf-8")
    if len(text) < 2000:
        raise RuntimeError("Training corpus is too small. Add much more text to data/train.txt.")

    data = make_stream(text)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    mcfg = cfg["model"]
    model = AuraGPT(
        vocab_size=VOCAB_SIZE,
        block_size=mcfg["block_size"],
        n_layer=mcfg["n_layer"],
        n_head=mcfg["n_head"],
        n_embd=mcfg["n_embd"],
        dropout=mcfg["dropout"],
    ).to(device)
    print(f"parameters: {count_parameters(model):,}")

    tcfg = cfg["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    warmup = tcfg["warmup_steps"]
    max_steps = tcfg["max_steps"]

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, max_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_val = float("inf")
    os.makedirs(Path(args.out).parent, exist_ok=True)

    for step in range(max_steps):
        x, y = get_batch(train_data, mcfg["block_size"], tcfg["batch_size"], device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        if step % tcfg["eval_interval"] == 0 or step == max_steps - 1:
            metrics = estimate_loss(model, train_data, val_data, cfg, device)
            print(f"step {step:>6} | train {metrics['train']:.4f} | val {metrics['val']:.4f} | lr {scheduler.get_last_lr()[0]:.6g}")
            if metrics["val"] < best_val:
                best_val = metrics["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": cfg,
                    "vocab_size": VOCAB_SIZE,
                    "step": step,
                    "val_loss": best_val,
                }, args.out)
                print(f"saved {args.out}")

    print("Training finished.")
    print("Important: a small from-scratch model is a learning project, not a ChatGPT-scale model. Better answers require a much larger, high-quality corpus and substantial compute.")


if __name__ == "__main__":
    main()
