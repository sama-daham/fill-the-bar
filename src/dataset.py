"""Fill-in-the-blank examples for a GPT-style model.

<drake> I left my<blank> inside the car<fill> keys<end>

With context, the lines before it come first, each ending in a line break:
<drake> we were running late again\n I left my<blank> inside the car<fill> keys<end>
"""
import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer, normalizers
from torch.utils.data import Dataset

from bpe import build_tokenizer

DATA = Path("data")
TOKENIZER_PATH = DATA / "tokenizer.json"
ARTISTS = [
    "Don Toliver", "Drake", "21 Savage", "Kendrick Lamar", "SZA", "Travis Scott", "The Weeknd",
]
PAD, BLANK, FILL, END = "<pad>", "<blank>", "<fill>", "<end>"
VOCAB_SIZE = 8000
PRETRAINED = "distilbert/distilgpt2"
MAX_BLANK = 5
IGNORE = -100  # cross_entropy skips targets with this value


def artist_tag(artist):
    return f"<{artist.lower().replace(' ', '_')}>"


SPECIAL_TOKENS = [PAD, BLANK, FILL, END] + [artist_tag(a) for a in ARTISTS]


def load_rows(split):
    with (DATA / f"{split}.jsonl").open() as f:
        return [json.loads(line) for line in f]


def train_tokenizer():
    """Learn a small vocabulary of word pieces from the training lines only."""
    texts = (" " + row["line"] for row in load_rows("train"))
    tokenizer = build_tokenizer(texts, VOCAB_SIZE, SPECIAL_TOKENS)
    tokenizer.save(str(TOKENIZER_PATH))
    return load_tokenizer()


def load_tokenizer(base="scratch"):
    if base == "scratch":
        return Tokenizer.from_file(str(TOKENIZER_PATH))
    # GPT-2's own vocabulary, plus our tags. Lowercased so both models see the same text.
    tokenizer = Tokenizer.from_pretrained(PRETRAINED)
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    return tokenizer


def choose_blank(line, rng):
    """Hide 1 to MAX_BLANK neighbouring words, never more than half the line."""
    words = line.split()
    size = rng.randint(1, max(1, min(MAX_BLANK, len(words) // 2)))
    start = rng.randint(0, len(words) - size)
    return words[:start], words[start : start + size], words[start + size :]


def format_example(artist, before, hidden, after, context=()):
    """Return (opening, question, answer). Each word carries its leading space, as in GPT-2."""
    spaced = lambda words: "".join(" " + w for w in words)
    opening = artist_tag(artist) + "".join(spaced(line.split()) + "\n" for line in context)
    question = f"{spaced(before)}{BLANK}{spaced(after)}{FILL}"
    return opening, question, f"{spaced(hidden)}{END}"


class LyricsDataset(Dataset):
    """grade="all" grades the whole line; grade="fill" grades only the answer and <end>.

    context is the most earlier lines to include. They are read but never graded.
    """

    def __init__(self, split, tokenizer, grade="all", context=0):
        if grade not in ("all", "fill"):
            raise ValueError(f"grade must be 'all' or 'fill', not {grade!r}")
        self.rows = load_rows(split)
        self.tokenizer = tokenizer
        self.grade = grade
        self.context = context
        self.fixed_blanks = split != "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        # Training gets a new blank every time. Val and test always get the same one,
        # so scores can be compared between epochs and models.
        rng = random.Random(i) if self.fixed_blanks else random
        blank = choose_blank(row["line"], rng)
        # Training sees anywhere from no context to all of it, so the model handles both.
        n = self.context if self.fixed_blanks else rng.randint(0, self.context)
        context = row["context"][-n:] if n else []
        opening, question, answer = (
            self.tokenizer.encode(part).ids for part in format_example(row["artist"], *blank, context)
        )
        ids = torch.tensor(opening + question + answer)
        x, y = ids[:-1], ids[1:].clone()  # y is x shifted by one: the next token
        if self.grade == "fill":
            y[: len(opening + question) - 1] = IGNORE
        else:
            y[: len(opening) - 1] = IGNORE
        return x, y


def collate(batch, pad_id):
    """Pad every example to the longest one in the batch, rounded up to a multiple of 8.

    Rounding means fewer different batch shapes, so the GPU can reuse its memory.
    """
    longest = -(-max(len(x) for x, _ in batch) // 8) * 8
    xs = torch.full((len(batch), longest), pad_id)
    ys = torch.full((len(batch), longest), IGNORE)
    for i, (x, y) in enumerate(batch):
        xs[i, : len(x)] = x
        ys[i, : len(y)] = y
    return xs, ys


if __name__ == "__main__":
    tok = train_tokenizer()
    print(f"vocabulary: {tok.get_vocab_size()} tokens, saved to {TOKENIZER_PATH}")
