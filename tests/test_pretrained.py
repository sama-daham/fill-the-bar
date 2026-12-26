"""Checks on the DistilGPT-2 setup. Run: .venv/bin/python tests/test_pretrained.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import IGNORE, PAD, SPECIAL_TOKENS, LyricsDataset, collate, load_rows, load_tokenizer
from model import PretrainedGPT

tok = load_tokenizer("distilgpt2")
model = PretrainedGPT(tok.get_vocab_size()).eval()
data = LyricsDataset("val", tok, "fill")
x, y = collate([data[i] for i in range(8)], tok.token_to_id(PAD))


def test_special_tokens_are_single_new_ids():
    ids = [tok.encode(t).ids for t in SPECIAL_TOKENS]
    assert all(len(i) == 1 for i in ids)
    assert sorted(i[0] for i in ids) == list(range(50257, 50257 + len(SPECIAL_TOKENS)))


def test_same_text_and_blanks_as_scratch():
    scratch = load_tokenizer()
    other = LyricsDataset("val", scratch, "fill")
    for i in range(500):
        a = tok.decode(data[i][0].tolist(), skip_special_tokens=False)
        assert a == scratch.decode(other[i][0].tolist(), skip_special_tokens=False)


def test_everything_fits():
    for split in ("train", "val", "test"):
        assert max(len(tok.encode(r["line"]).ids) for r in load_rows(split)) + 10 < model.max_len


@torch.no_grad()
def test_cannot_see_the_future():
    changed = x.clone()
    changed[:, 6:] = 100
    assert torch.allclose(model(x)[0][:, :6], model(changed)[0][:, :6], atol=1e-3)


@torch.no_grad()
def test_loss_matches_scoring_every_position():
    full = torch.nn.functional.cross_entropy(
        model(x)[0].flatten(0, 1), y.flatten(), ignore_index=IGNORE
    )
    assert abs(full - model(x, y)[1]) < 1e-4


@torch.no_grad()
def test_padding_does_not_change_loss():
    wide_x = torch.cat([x, torch.full((8, 10), tok.token_to_id(PAD))], dim=1)
    wide_y = torch.cat([y, torch.full((8, 10), IGNORE)], dim=1)
    assert abs(model(x, y)[1] - model(wide_x, wide_y)[1]) < 1e-4


def test_tag_extra_only_touches_tags():
    boosted = PretrainedGPT(tok.get_vocab_size(), tag_extra=True).eval()
    boosted.load_state_dict(model.state_dict(), strict=False)
    with torch.no_grad():  # it starts at zero, so nothing changes yet
        assert torch.allclose(boosted(x)[0], model(x)[0], atol=1e-3)
    boosted(x, y)[1].backward()
    used = {i - boosted.old_vocab for i in x.unique().tolist() if i >= boosted.old_vocab}
    moved = set(boosted.tag_extra.grad.abs().sum(1).nonzero().flatten().tolist())
    assert moved and moved <= used

    with torch.no_grad():
        boosted.tag_extra += 1
        words = torch.tensor([tok.encode(" i left my keys").ids])
        assert torch.allclose(boosted.embed(words), boosted.gpt2.transformer.wte(words))
        assert not torch.allclose(boosted.embed(x), boosted.gpt2.transformer.wte(x))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
