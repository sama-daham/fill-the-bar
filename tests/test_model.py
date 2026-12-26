"""Checks on the model. Run: .venv/bin/python tests/test_model.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import (
    END, FILL, IGNORE, PAD, SPECIAL_TOKENS, LyricsDataset, collate, load_tokenizer,
)
from model import GPT, GPTConfig

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = load_tokenizer()
pad_id, fill_id, end_id = (tok.token_to_id(t) for t in (PAD, FILL, END))


def batch(size, grade="all", split="val"):
    data = LyricsDataset(split, tok, grade)
    return collate([data[i] for i in range(size)], pad_id)


def new_model(**changes):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=tok.get_vocab_size(), **changes))


def test_everything_fits():
    limit = GPTConfig().max_len
    for split in ("train", "val", "test"):
        data = LyricsDataset(split, tok)
        assert max(len(x) for x, _ in data) <= limit


def test_untrained_loss_is_a_uniform_guess():
    x, y = batch(64)
    _, loss = new_model().eval()(x, y)
    assert abs(loss.item() - math.log(tok.get_vocab_size())) < 0.3, loss.item()


def test_cannot_see_the_future():
    model = new_model().eval()
    x, _ = batch(8)
    changed = x.clone()
    changed[:, 6:] = torch.randint(20, tok.get_vocab_size(), changed[:, 6:].shape)
    a, b = model(x)[0], model(changed)[0]
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)
    assert not torch.allclose(a[:, 6:], b[:, 6:], atol=1e-3)


def test_padding_does_not_change_loss():
    model = new_model().eval()
    x, y = batch(8)
    wide_x = torch.cat([x, torch.full((8, 10), pad_id)], dim=1)
    wide_y = torch.cat([y, torch.full((8, 10), IGNORE)], dim=1)
    assert abs(model(x, y)[1].item() - model(wide_x, wide_y)[1].item()) < 1e-4


def test_can_memorize_one_batch():
    model = new_model(dropout=0.0).to(device).train()
    x, y = batch(16, "fill")
    x, y = x.to(device), y.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(150):
        loss = model(x, y)[1]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05, loss.item()

    # It should now write those exact answers back.
    for ids, targets in zip(x.tolist(), y.tolist()):
        prompt = ids[: ids.index(fill_id) + 1]
        answer = [t for t in targets if t not in (IGNORE, end_id)]
        assert model.fill(prompt, end_id, temperature=0) == answer


def test_fill_never_writes_banned_tokens():
    model = new_model().to(device)
    banned = [i for i in range(len(SPECIAL_TOKENS)) if i != end_id]
    x, _ = batch(1)
    written = [t for _ in range(20) for t in model.fill(x[0].tolist()[:5], end_id, banned)]
    assert written and not set(written) & set(banned)


if __name__ == "__main__":
    print("device:", device, "| values:", f"{sum(p.numel() for p in new_model().parameters()):,}")
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
