"""Score saved models on held-out lines.

.venv/bin/python src/evaluate.py scratch-all distil-all

Models with different vocabularies cut words into different tokens, so loss per token
can't be compared between them. Loss per line can: it scores the same missing words.
"""
import argparse
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ARTISTS, IGNORE, PAD, LyricsDataset, artist_tag, collate, load_tokenizer
from model import load_checkpoint
from train import MODELS, show_samples


@torch.no_grad()
def swap_losses(model, tokenizer, split, device, context=0):
    """Loss of each line's real fill under every artist's tag: (lines, artists)."""
    model.eval()
    data = LyricsDataset(split, tokenizer, "fill", context)
    pad = partial(collate, pad_id=tokenizer.token_to_id(PAD))
    tags = [tokenizer.token_to_id(artist_tag(a)) for a in ARTISTS]
    rows, tokens = [], 0
    for x, y in DataLoader(data, 64, collate_fn=pad):
        tokens += (y != IGNORE).sum().item()
        x, y, losses = x.to(device), y.to(device), []
        graded = y != IGNORE
        for tag in tags:
            x[:, 0] = tag
            scores, _ = model(x, y)
            if scores.dim() == 3:  # the scratch model scores every position
                scores = scores[graded]
            loss = torch.zeros(y.shape, device=device)
            loss[graded] = F.cross_entropy(scores, y[graded], reduction="none")
            losses.append(loss.sum(1))
        rows.append(torch.stack(losses, dim=1).cpu())
    truth = torch.tensor([ARTISTS.index(r["artist"]) for r in data.rows])
    return torch.cat(rows), truth, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="save test for the end")
    parser.add_argument("--context", type=int, help="earlier lines to show (default: as trained)")
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    for name in args.names:
        model, saved = load_checkpoint(MODELS / f"{name}.pt", device)
        tokenizer = load_tokenizer(saved["args"].get("base", "scratch"))
        context = saved["args"].get("context", 0) if args.context is None else args.context
        losses, truth, tokens = swap_losses(model, tokenizer, args.split, device, context)
        real = losses.gather(1, truth[:, None])
        hit = (losses.argmin(1) == truth).float()
        by_artist = {a: hit[truth == i].mean().item() for i, a in enumerate(ARTISTS)}
        print(f"\n{name} (epoch {saved['epoch']}) on {args.split}, {context} earlier lines")
        print(f"  loss per line {real.mean():.3f}, per token {real.sum() / tokens:.3f}")
        print(f"  artist swap: right tag wins {hit.mean():.1%}, chance {1 / len(ARTISTS):.1%}")
        share = truth.bincount(minlength=len(ARTISTS)).max().item() / len(truth)
        print(f"  balanced: {sum(by_artist.values()) / len(by_artist):.1%} (each artist counts equally), "
              f"always guessing the biggest artist would get {share:.1%} unbalanced")
        print("   ", ", ".join(f"{a} {v:.0%}" for a, v in by_artist.items()))
        torch.manual_seed(0)
        show_samples(model, tokenizer, ["Drake", "SZA", "21 Savage"])


if __name__ == "__main__":
    main()
