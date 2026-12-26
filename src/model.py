"""A small GPT, written from scratch.

Shapes: B = examples in the batch, T = tokens per example, C = numbers per token.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import IGNORE, PRETRAINED


@dataclass
class GPTConfig:
    vocab_size: int = 8000
    max_len: int = 128
    n_blocks: int = 4
    n_heads: int = 4
    width: int = 256
    dropout: float = 0.2


class Attention(nn.Module):
    """Each token gathers information from itself and the tokens before it."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.width % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.weight_dropout = nn.Dropout(cfg.dropout)
        self.out_dropout = nn.Dropout(cfg.dropout)
        not_future = torch.ones(cfg.max_len, cfg.max_len, dtype=torch.bool).tril()
        self.register_buffer("not_future", not_future, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # query: what am I looking for?  key: what do I contain?  value: what do I pass on?
        # Heads run side by side, so each can look for something different.
        q, k, v = (
            part.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        # How well each token's query matches every key: (B, heads, T, T)
        scores = q @ k.transpose(-2, -1) / k.size(-1) ** 0.5
        # A score of -inf becomes a weight of 0, so later tokens can't be seen.
        scores = scores.masked_fill(~self.not_future[:T, :T], float("-inf"))
        weights = self.weight_dropout(scores.softmax(dim=-1))
        gathered = (weights @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_dropout(self.out(gathered))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attention = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width),
            nn.GELU(),
            nn.Linear(4 * cfg.width, cfg.width),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        # "x +" means each step adds to what is there instead of replacing it.
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class FillsBlanks:
    """Lets a model write the missing words. Needs a max_len and forward(ids) -> scores, loss."""

    @torch.no_grad()
    def fill(self, prompt_ids, end_id, banned_ids=(), max_new=16, temperature=0.8, top_k=50):
        """Write the missing words for one prompt. temperature=0 always takes the top token."""
        was_training = self.training
        self.eval()
        ids = torch.tensor([prompt_ids], device=next(self.parameters()).device)
        new = []
        for _ in range(min(max_new, self.max_len - len(prompt_ids))):
            scores = self(ids)[0][0, -1]
            scores[list(banned_ids)] = float("-inf")
            if temperature == 0:
                token = scores.argmax().view(1)
            else:
                best, best_ids = scores.topk(min(top_k, scores.numel()))
                pick = torch.multinomial((best / temperature).softmax(-1), 1)
                token = best_ids[pick]
            if token.item() == end_id:
                break
            new.append(token.item())
            ids = torch.cat([ids, token.view(1, 1)], dim=1)
        self.train(was_training)
        return new

    def last_scores(self, ids):
        """Next-token scores after the last token of each row."""
        return self(ids)[0][:, -1]

    @torch.no_grad()
    def fill_many(self, ids, end_id, banned_ids=(), max_new=16, temperature=0.8, top_k=50):
        """One random fill for every row of ids, all at once. Rows must be the same length."""
        self.eval()
        rows, done = [[] for _ in ids], [False] * len(ids)
        for _ in range(min(max_new, self.max_len - ids.size(1))):
            scores = self.last_scores(ids)
            scores[:, list(banned_ids)] = float("-inf")
            best, best_ids = scores.topk(min(top_k, scores.size(1)))
            pick = torch.multinomial((best / temperature).softmax(-1), 1)
            tokens = best_ids.gather(1, pick)
            for i, token in enumerate(tokens[:, 0].tolist()):
                done[i] = done[i] or token == end_id
                if not done[i]:
                    rows[i].append(token)
            if all(done):
                break
            ids = torch.cat([ids, tokens], dim=1)
        # A fill that never ended was cut off mid-thought, so drop it.
        return [row if finished else [] for row, finished in zip(rows, done)]

class GPT(FillsBlanks, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.max_len = cfg.max_len
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position_embedding = nn.Embedding(cfg.max_len, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.norm = nn.LayerNorm(cfg.width)
        self.output = nn.Linear(cfg.width, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Each block adds to x twice, so start those additions small.
        for block in self.blocks:
            for layer in (block.attention.out, block.feed_forward[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * cfg.n_blocks) ** 0.5)
        # Reading a token and predicting it use the same table, which saves 2M values.
        self.output.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        """Return next-token scores (B, T, vocab), and the loss if targets are given."""
        T = ids.size(1)
        positions = torch.arange(T, device=ids.device)
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        scores = self.output(self.norm(x))
        return scores, None if targets is None else next_token_loss(scores, targets)


class PretrainedGPT(FillsBlanks, nn.Module):
    """DistilGPT-2 with room for our special tokens, used the same way as GPT."""

    def __init__(self, vocab_size, max_len=128, tag_extra=False):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.max_len = max_len
        self.gpt2 = AutoModelForCausalLM.from_pretrained(PRETRAINED)
        self.old_vocab = self.gpt2.config.vocab_size
        self.gpt2.resize_token_embeddings(vocab_size)
        # Our tags start out meaningless. This adds a part to each one that can be
        # trained with bigger steps, while GPT-2's own values keep their small steps.
        self.tag_extra = None
        if tag_extra:
            width = self.gpt2.config.n_embd
            self.tag_extra = nn.Parameter(torch.zeros(vocab_size - self.old_vocab, width))

    def embed(self, ids):
        x = self.gpt2.transformer.wte(ids)
        if self.tag_extra is None:
            return x
        is_tag = ids >= self.old_vocab
        extra = self.tag_extra[(ids - self.old_vocab).clamp(min=0)]
        return x + extra * is_tag.unsqueeze(-1)

    def last_scores(self, ids):
        x = self.gpt2.transformer(inputs_embeds=self.embed(ids), use_cache=False).last_hidden_state
        return self.gpt2.lm_head(x[:, -1])

    def forward(self, ids, targets=None):
        # Padding is always at the end, where earlier tokens can't see it.
        x = self.gpt2.transformer(inputs_embeds=self.embed(ids), use_cache=False).last_hidden_state
        if targets is None:
            return self.gpt2.lm_head(x), None
        # Scoring 50,000 tokens is the expensive part, so only do it where we grade.
        graded = targets != IGNORE
        scores = self.gpt2.lm_head(x[graded])
        return scores, F.cross_entropy(scores, targets[graded])


def next_token_loss(scores, targets):
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)


def load_checkpoint(path, device):
    """Rebuild a saved model. Returns (model, checkpoint)."""
    saved = torch.load(path, map_location=device)
    if saved["args"].get("base", "scratch") == "scratch":
        model = GPT(GPTConfig(**saved["config"]))
    else:
        model = PretrainedGPT(**saved["config"])
    model.load_state_dict(saved["model"])
    return model.to(device), saved
