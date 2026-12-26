"""Fill in a lyric the way an artist would.

.venv/bin/python src/fill.py                                         (asks you for lines)
.venv/bin/python src/fill.py "I left my ___ inside the car" --artist sza
.venv/bin/python src/fill.py "I left my ___ inside the car"          (all seven artists)
.venv/bin/python src/fill.py "I left my ___ inside the car" --previous "we were running late" "I was half asleep"
"""
import argparse
import os
import re

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import torch

from dataset import ARTISTS, END, SPECIAL_TOKENS, format_example, load_tokenizer
from model import load_checkpoint
from prepare_data import clean_text
from rerank import FitScorer, keep_best_fitting
from train import MODELS

CANDIDATES = 20  # fills to write before choosing which to show
BLANK_MARK = re.compile(r"<blank>|_+")


def parse_line(line):
    """Split a line at its blank: (before, punctuation touching the blank, after)."""
    parts = BLANK_MARK.split(clean_text(line))
    if len(parts) != 2:
        raise ValueError(f"mark one blank with ___ (found {len(parts) - 1})")
    before, after = parts
    if not (before + after).strip():
        raise ValueError("add some words around the blank")
    touching = re.match(r"[^\w\s'(]*", after).group()
    return before.strip(), touching, after[len(touching) :].strip()


def find_artists(text):
    """Accept a name, the start of one, a number from the list, or 'all'."""
    text = text.strip().lower()
    if text in ("", "all"):
        return ARTISTS
    if text.isdigit() and 1 <= int(text) <= len(ARTISTS):
        return [ARTISTS[int(text) - 1]]
    names = {a: a.lower().removeprefix("the ") for a in ARTISTS}
    found = [a for a in ARTISTS if a.lower().startswith(text) or names[a].startswith(text)]
    if len(found) != 1:
        raise ValueError(f"which artist is {text!r}? Choose from: {', '.join(ARTISTS)}")
    return found


class Filler:
    def __init__(self, name, rerank=True):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, saved = load_checkpoint(MODELS / f"{name}.pt", device)
        self.model.eval()
        self.fit = FitScorer(device) if rerank else None
        self.tokenizer = load_tokenizer(saved["args"].get("base", "scratch"))
        self.context = saved["args"].get("context", 0)  # earlier lines it can use
        self.end_id = self.tokenizer.token_to_id(END)
        banned = [t for t in SPECIAL_TOKENS if t != END] + ["<|endoftext|>"]
        ids = [self.tokenizer.token_to_id(t) for t in banned]
        self.banned = [i for i in ids if i is not None]

    def fills(self, line, artist, count, temperature, previous=()):
        """Up to `count` different fills for one line. `previous` is the lines before it."""
        before, touching, after = parse_line(line)
        previous = [clean_text(p) for p in previous if p.strip()]
        previous = previous[-self.context :] if self.context else []
        opening, question, _ = format_example(artist, before.split(), [], after.split(), previous)
        ids = self.tokenizer.encode(opening).ids + self.tokenizer.encode(question).ids
        if len(ids) > self.model.max_len - 20:
            raise ValueError("that line is too long")
        if temperature == 0:
            written = [self.model.fill(ids, self.end_id, self.banned, temperature=0)]
        else:
            rows = torch.tensor([ids] * CANDIDATES, device=next(self.model.parameters()).device)
            written = self.model.fill_many(rows, self.end_id, self.banned, temperature=temperature)
        texts = [text for text in (self.tokenizer.decode(new).strip() for new in written) if text]
        if self.fit and after and len(texts) > 1:
            texts = keep_best_fitting(texts, self.fit(before, texts, after))
        found = {}
        for text in texts:
            if touching:  # you already typed the punctuation after the blank
                text = text.rstrip(",.!?;:")
            if text:
                found.setdefault(text.lower().rstrip(",.!?;:"), text)
            if len(found) == count:
                break
        return list(found.values())


def show(filler, line, artists, count, temperature, previous=()):
    before, touching, after = parse_line(line)
    for artist in artists:
        print(f"\n{artist}")
        for text in filler.fills(line, artist, count, temperature, previous):
            bold = f"\033[1m{text}\033[0m" if os.isatty(1) else f"[{text}]"
            print("  " + " ".join(p for p in (before, bold + touching, after) if p))
    print()


def main():
    parser = argparse.ArgumentParser(description="Fill in a lyric the way an artist would.")
    parser.add_argument("line", nargs="?", help='a line with ___ for the blank, in quotes')
    parser.add_argument("--artist", default="all", help="a name, or 'all' (default)")
    parser.add_argument("--previous", nargs="+", default=[], metavar="LINE",
                        help="up to two lines that come before it, in order")
    parser.add_argument("--count", type=int, default=3, help="fills per artist")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="0 = always the most likely fill, higher = more surprising")
    parser.add_argument("--no-rerank", action="store_true",
                        help="show fills as written, without checking how well they fit")
    parser.add_argument("--model", default="distil-context")
    args = parser.parse_args()

    if args.line:
        try:
            parse_line(args.line)
            artists = find_artists(args.artist)
        except ValueError as error:
            parser.error(str(error))
        filler = Filler(args.model, not args.no_rerank)
        if args.previous and not filler.context:
            parser.error(f"{args.model} wasn't trained to use previous lines")
        show(filler, args.line, artists, args.count, args.temperature, args.previous)
        return

    print("Loading the model...")
    filler = Filler(args.model, not args.no_rerank)
    print("Type a line with ___ for the blank. Press Enter on an empty line to quit.")
    print("Artists: " + ", ".join(f"{i} {a}" for i, a in enumerate(ARTISTS, 1)))
    while True:
        try:
            line = input("\nLine: ").strip()
            if not line:
                break
            parse_line(line)
            artists = find_artists(input("Artist (name, number, or Enter for all): "))
            previous = []
            while len(previous) < filler.context:
                n = len(previous) + 1
                text = input(f"Previous line {n} of up to {filler.context}, in order (Enter to skip): ")
                if not text.strip():
                    break
                previous.append(text)
            show(filler, line, artists, args.count, args.temperature, previous)
        except ValueError as error:
            print(f"  {error}")
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
