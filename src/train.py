"""Train a model, keeping the version with the lowest validation loss.

.venv/bin/python src/train.py --grade all --name scratch-all
.venv/bin/python src/train.py --base distilgpt2 --lr 5e-5 --epochs 6 --patience 2 --name distil-all
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import (
    END, FILL, IGNORE, PAD, SPECIAL_TOKENS, LyricsDataset, artist_tag, collate, load_tokenizer,
)
from model import GPT, GPTConfig, PretrainedGPT, load_checkpoint

MODELS = Path("models")
SAMPLE = "I left my<blank> inside the car"  # made-up line, printed as we go


def balanced_sampler(rows, strength):
    """Show smaller artists more often. 0 = as they come, 1 = every artist equally."""
    counts = Counter(row["artist"] for row in rows)
    weights = [counts[row["artist"]] ** -strength for row in rows]
    return WeightedRandomSampler(weights, num_samples=len(rows))


def learning_rate(step, total, peak, warmup):
    """Ramp up, then slowly down: small careful steps at the start and at the end."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def free_memory():
    """Give back GPU memory that PyTorch is keeping but not using."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def evaluate(model, loader, device):
    """Average loss per graded token."""
    model.eval()
    free_memory()
    total, graded = 0.0, 0
    for x, y in loader:
        n = (y != IGNORE).sum().item()
        total += model(x.to(device), y.to(device))[1].item() * n
        graded += n
    model.train()
    free_memory()
    return total / graded


def show_samples(model, tokenizer, artists):
    end_id = tokenizer.token_to_id(END)
    banned = [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS if t != END]
    for artist in artists:
        prompt = tokenizer.encode(f"{artist_tag(artist)} {SAMPLE}{FILL}").ids
        fills = [tokenizer.decode(model.fill(prompt, end_id, banned)).strip() for _ in range(3)]
        print(f"    {artist}: {' | '.join(fills)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="scratch")
    parser.add_argument("--base", choices=["scratch", "distilgpt2"], default="scratch")
    parser.add_argument("--grade", choices=["all", "fill"], default="all")
    parser.add_argument("--epochs", type=int, default=30, help="most passes through the data")
    parser.add_argument("--patience", type=int, default=4, help="stop after this many without improving")
    parser.add_argument("--max-steps", type=int, help="end each epoch early, for a quick test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--context", type=int, default=0, help="most earlier lines to show (up to 2)")
    parser.add_argument("--init", help="start from this saved model instead of from the beginning")
    parser.add_argument("--tag-lr", type=float, help="distilgpt2 only: bigger steps for our new tags")
    parser.add_argument("--balance", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.2, help="scratch model only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)  # the blanks are chosen with Python's own random
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = load_tokenizer(args.base)
    pad = partial(collate, pad_id=tokenizer.token_to_id(PAD))

    train_data = LyricsDataset("train", tokenizer, args.grade, args.context)
    train_loader = DataLoader(
        train_data, args.batch_size, collate_fn=pad,
        sampler=balanced_sampler(train_data.rows, args.balance),
    )
    # Val always grades the fill only, so every training setup is scored the same way.
    val_loader = DataLoader(LyricsDataset("val", tokenizer, "fill", args.context), 128, collate_fn=pad)

    if args.base == "scratch":
        config = asdict(GPTConfig(vocab_size=tokenizer.get_vocab_size(), dropout=args.dropout))
        model = GPT(GPTConfig(**config)).to(device)
    else:
        config = {"vocab_size": tokenizer.get_vocab_size(), "tag_extra": args.tag_lr is not None}
        model = PretrainedGPT(**config).to(device).train()
    if args.init:
        start, _ = load_checkpoint(MODELS / f"{args.init}.pt", device)
        model.load_state_dict(start.state_dict())
        del start
    # Weight decay pulls values toward zero, but only makes sense for the big tables.
    params = list(model.parameters())
    tag_params = [p for name, p in model.named_parameters() if name == "tag_extra"]
    main_params = [p for name, p in model.named_parameters() if name != "tag_extra"]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in main_params if p.dim() >= 2], "weight_decay": 0.1, "peak": args.lr},
            {"params": [p for p in main_params if p.dim() < 2], "weight_decay": 0.0, "peak": args.lr},
            *({"params": [p], "weight_decay": 0.0, "peak": args.tag_lr} for p in tag_params),
        ],
        lr=args.lr, betas=(0.9, 0.95),
    )

    MODELS.mkdir(exist_ok=True)
    total_steps, step = args.epochs * len(train_loader), 0
    best, best_epoch, history = float("inf"), 0, []
    print(f"{args.name}: {device}, grade={args.grade}, before training: "
          f"val {evaluate(model, val_loader, device):.3f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        started, running = time.time(), torch.zeros((), device=device)
        for x, y in islice(train_loader, args.max_steps):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, group["peak"], warmup=200)
            _, loss = model(x.to(device), y.to(device))  # 1. predict, 2. measure
            optimizer.zero_grad()
            loss.backward()  # 3. how did each value affect the loss?
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()  # 4. nudge every value
            running += loss.detach()
            step += 1
            if step % 50 == 0:
                free_memory()

        train_loss, val_loss = running.item() / (args.max_steps or len(train_loader)), evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        improved = val_loss < best
        print(f"epoch {epoch:2d}  train {train_loss:.3f}  val {val_loss:.3f}"
              f"  {time.time() - started:.0f}s{'  saved' if improved else ''}", flush=True)
        if improved:
            best, best_epoch = val_loss, epoch
            torch.save(
                {"model": model.state_dict(), "config": config,
                 "args": vars(args), "epoch": epoch, "val": val_loss},
                MODELS / f"{args.name}.pt",
            )
        elif epoch - best_epoch >= args.patience:
            print(f"no improvement for {args.patience} epochs, stopping")
            break

    (MODELS / f"{args.name}.json").write_text(json.dumps(history, indent=1))
    model, _ = load_checkpoint(MODELS / f"{args.name}.pt", device)
    print(f"best: epoch {best_epoch}, val {best:.3f}")
    show_samples(model, tokenizer, ["Drake", "SZA", "21 Savage"])


if __name__ == "__main__":
    main()
