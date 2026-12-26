"""Checks on the prepared data and dataset. Run: .venv/bin/python tests/test_dataset.py"""
import random
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import (
    ARTISTS, BLANK, END, FILL, IGNORE, PAD, SPECIAL_TOKENS,
    LyricsDataset, artist_tag, choose_blank, collate, format_example, load_rows, load_tokenizer,
)
from prepare_data import label_is_ours, normalize

tok = load_tokenizer()
rows = {s: load_rows(s) for s in ("train", "val", "test")}


def test_no_leakage():
    lines = {s: {normalize(r["line"]) for r in rs} for s, rs in rows.items()}
    songs = {s: {(r["artist"], r["title"]) for r in rs} for s, rs in rows.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not lines[a] & lines[b]
        assert not songs[a] & songs[b]


def test_labels():
    cases = {
        ("Chorus", "Drake"): True, ("Verse 2: Drake", "Drake"): True, ("Drake", "Drake"): True,
        ("Verse 2: Lil Wayne", "Drake"): False, ("Hook: Drake & Future", "Drake"): False,
        ("Verse 1: 21 Savage", "21 Savage"): True, ("Verse 1 - 21 Savage", "21 Savage"): True,
        ("Kendrick", "Kendrick Lamar"): True, ("Verse 1: ?", "Drake"): False,
        ("Produced by T-Minus", "Drake"): None, ("Instrumental Break", "SZA"): None,
    }
    for (label, artist), expected in cases.items():
        assert label_is_ours(label, artist) is expected, (label, artist)


def test_special_tokens():
    for i, token in enumerate(SPECIAL_TOKENS):
        assert tok.encode(token).ids == [i], token


def test_tokenizer_keeps_text():
    for row in rows["val"] + rows["test"]:
        text = " " + row["line"].lower()
        assert tok.decode(tok.encode(text).ids) == text, text


def test_blank_rebuilds_line():
    rng = random.Random(0)
    for row in rows["train"][:5000]:
        words = row["line"].split()
        before, hidden, after = choose_blank(row["line"], rng)
        assert before + hidden + after == words
        assert 1 <= len(hidden) <= min(5, max(1, len(words) // 2))


def test_targets():
    graded_all, graded_fill = (LyricsDataset("val", tok, g) for g in ("all", "fill"))
    fill_id, end_id = tok.token_to_id(FILL), tok.token_to_id(END)
    for i in range(500):
        x, y = graded_all[i]
        assert torch.equal(x[1:], y[:-1]) and y[-1] == end_id
        x2, y2 = graded_fill[i]
        assert torch.equal(x, x2)
        start = (x == fill_id).nonzero().item()
        assert (y2[:start] == IGNORE).all() and torch.equal(y2[start:], y[start:])


def test_blanks_fixed_only_when_held_out():
    val, train = LyricsDataset("val", tok), LyricsDataset("train", tok)
    assert all(torch.equal(val[i][0], val[i][0]) for i in range(100))
    assert len({tuple(train[0][0].tolist()) for _ in range(30)}) > 1


def test_batches():
    data = LyricsDataset("train", tok, "fill")
    pad = tok.token_to_id(PAD)
    for x, y in DataLoader(data, batch_size=64, shuffle=True, collate_fn=partial(collate, pad_id=pad)):
        assert x.shape == y.shape and x.dtype == y.dtype == torch.int64
        assert (y[x == pad] == IGNORE).all() and x.max() < tok.get_vocab_size()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
