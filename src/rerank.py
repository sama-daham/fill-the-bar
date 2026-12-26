"""Choose fills that lead smoothly into the rest of the line.

Our model writes the fills, so the style is its job. A plain DistilGPT-2, which has never
seen our lyrics, then checks one thing: how expected are the words AFTER the blank, given
the words before it plus this fill? "my mind in | inside the car" scores badly.
"""
import torch
import torch.nn.functional as F

from dataset import IGNORE, load_tokenizer
from model import PretrainedGPT

START = "<|endoftext|>"


def keep_best_fitting(fills, scores):
    """Drop the worse half and keep the rest in the order they were written.

    Always showing the very best fits would give nearly the same answers every time.
    """
    ranked = sorted(range(len(fills)), key=lambda i: -scores[i])
    return [fills[i] for i in sorted(ranked[: max(1, len(fills) // 2)])]


class FitScorer:
    def __init__(self, device):
        self.device = device
        self.tokenizer = load_tokenizer("distilgpt2")
        self.model = PretrainedGPT(self.tokenizer.get_vocab_size()).to(device).eval()

    @torch.no_grad()
    def __call__(self, before, fills, after, batch_size=128):
        """Log-probability of `after` following each fill. Higher is a better fit."""
        return self.score([(before, fill, after) for fill in fills], batch_size)

    @torch.no_grad()
    def score(self, triples, batch_size=128):
        encode = lambda text: self.tokenizer.encode(" " + text).ids if text else []
        start = self.tokenizer.token_to_id(START)
        scores = []
        for k in range(0, len(triples), batch_size):
            rows = []
            for before, fill, after in triples[k : k + batch_size]:
                rows.append(([start] + encode(f"{before} {fill}".strip()), encode(after)))
            longest = -(-max(len(a) + len(b) for a, b in rows) // 8) * 8
            x = torch.zeros((len(rows), longest), dtype=torch.long)
            y = torch.full((len(rows), longest), IGNORE)
            for i, (a, b) in enumerate(rows):
                x[i, : len(a + b)] = torch.tensor(a + b)
                if b:
                    y[i, len(a) - 1 : len(a + b) - 1] = torch.tensor(b)
            x, y = x.to(self.device), y.to(self.device)
            graded = y != IGNORE
            loss = torch.zeros(y.shape, device=self.device)
            if graded.any():
                loss[graded] = F.cross_entropy(self.model(x, y)[0], y[graded], reduction="none")
            scores += (-loss.sum(1)).tolist()
        return scores
