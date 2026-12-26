"""Byte-pair encoding: learn a vocabulary of common word pieces.

Start with single characters, then repeatedly glue together the pair of neighbouring
pieces that appears most often. Common words end up as one token, rare ones as several.
"""
import heapq
import re
from collections import Counter, defaultdict

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

# Text is split into words, numbers and punctuation first, and merges never cross a split.
# "Ġ" is how the byte-level alphabet writes a space, so " keys" becomes "Ġkeys".
SPLIT = r"Ġ?[a-z']+|Ġ?[0-9]+|Ġ?[^a-z0-9'Ġ]+|Ġ"


def byte_alphabet():
    """GPT-2's mapping from each of the 256 bytes to a printable character."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    return {b: chr(b) for b in printable} | {b: chr(256 + i) for i, b in enumerate(others)}


def learn_merges(texts, max_merges, min_count=2):
    alphabet = byte_alphabet()
    word_counts = Counter()
    for text in texts:
        mapped = "".join(alphabet[b] for b in text.lower().encode())
        word_counts.update(re.findall(SPLIT, mapped))

    words = [list(w) for w in word_counts]
    counts = list(word_counts.values())
    pair_counts, words_with = Counter(), defaultdict(set)
    for i, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += counts[i]
            words_with[pair].add(i)

    # The heap finds the most common pair quickly. Out-of-date entries are skipped.
    heap = [(-n, pair) for pair, n in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    while heap and len(merges) < max_merges:
        n, pair = heapq.heappop(heap)
        if -n != pair_counts[pair]:
            continue
        if -n < min_count:
            break
        merges.append(pair)
        changed = set()
        for i in words_with.pop(pair):
            old, new, k = words[i], [], 0
            while k < len(old):
                if tuple(old[k : k + 2]) == pair:
                    new.append(old[k] + old[k + 1])
                    k += 2
                else:
                    new.append(old[k])
                    k += 1
            for p in zip(old, old[1:]):
                pair_counts[p] -= counts[i]
                changed.add(p)
            for p in zip(new, new[1:]):
                pair_counts[p] += counts[i]
                words_with[p].add(i)
                changed.add(p)
            words[i] = new
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
    return merges


def build_tokenizer(texts, vocab_size, special_tokens):
    pieces = special_tokens + sorted(byte_alphabet().values())
    merges = learn_merges(texts, vocab_size - len(pieces))
    # Two different merges can spell the same piece, so remove duplicates.
    pieces = list(dict.fromkeys(pieces + [a + b for a, b in merges]))
    vocab = {piece: i for i, piece in enumerate(pieces)}

    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Lowercase(), normalizers.ByteLevel()]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(SPLIT), behavior="isolated")
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens)
    return tokenizer
