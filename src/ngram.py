"""An n-gram language model written from scratch: how likely is the next word (or letter) after the last few?

Run:  .venv/Scripts/python src/ngram.py word 3 1      (kind, order, share of the text to learn from)
      .venv/Scripts/python src/ngram.py char 8 1

Counting alone gives probability 0 to everything not seen in the text. Kneser-Ney smoothing solves this:
  1. take a small discount D from every count,
  2. give the saved probability to the model with one word less of context ("backing off"),
  3. in the shorter models, count in how many different contexts a word appears, not how often.
An n-gram is stored as one whole number (BITS per token), so that sorting and searching are fast.
"""
import json
import sys
from collections import Counter

import numpy as np
from numba import njit

from common import DATA, MODELS

START, END, UNKNOWN = 0, 1, 2
LETTERS = " абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя"
BITS = {"word": 21, "char": 6}
MIN_WORD_COUNT = 3  # rarer words become "unknown"
PRUNE_FROM, PRUNE = 3, 1  # n-grams of this length or longer are forgotten if they were seen only once


@njit(cache=True)
def find(keys, key):
    low, high = 0, len(keys)
    while low < high:
        middle = (low + high) >> 1
        if keys[middle] < key:
            low = middle + 1
        else:
            high = middle
    return low if low < len(keys) and keys[low] == key else -1


@njit(cache=True)
def score_keys(keys, order, bits, grams, values, contexts, backoffs, first):
    """Natural log probability of the last token of each n-gram, given the tokens before it."""
    out = np.empty(len(keys), np.float32)
    for i in range(len(keys)):
        key, total = keys[i], 0.0
        for k in range(order, 1, -1):
            at = find(grams[k - 2], key)
            if at >= 0:
                total += values[k - 2][at]
                break
            at = find(contexts[k - 2], key >> bits)
            if at >= 0:
                total += backoffs[k - 2][at]
            key &= (1 << (bits * (k - 1))) - 1
        else:
            total += first[key]
        out[i] = total
    return out


def merge(keys, counts):
    """Add up the counts of equal keys. Returns sorted keys."""
    order = np.argsort(keys, kind="stable")
    keys, counts = keys[order], counts[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return keys[starts], np.add.reduceat(counts, starts)


def count_ngrams(ids, order, bits, chunk=8_000_000):
    """Count all n-grams of the longest length. In pieces, to need little memory."""
    parts = []
    for begin in range(0, len(ids), chunk):
        piece = ids[max(0, begin - order + 1) : begin + chunk].astype(np.int64)
        key = np.zeros(len(piece) - order + 1, np.int64)
        for j in range(order):
            key = (key << bits) | piece[j : len(piece) - order + 1 + j]
        key = key[piece[order - 1 :] != START]
        keys, counts = np.unique(key, return_counts=True)
        parts.append((keys, counts.astype(np.int32)))
        if len(parts) == 4:
            parts = [merge(*(np.concatenate(x) for x in zip(*parts)))]
    return merge(*(np.concatenate(x) for x in zip(*parts)))


class NGram:
    def __init__(self, kind, order, first, tables):
        self.kind, self.order, self.bits, self.first = kind, order, BITS[kind], first
        self.grams, self.values, self.contexts, self.backoffs = (tuple(t[i] for t in tables) for i in range(4))

    def score(self, keys, order=None):
        return score_keys(np.asarray(keys, np.int64), order or self.order, self.bits, self.grams, self.values, self.contexts, self.backoffs, self.first)

    @classmethod
    def train(cls, kind, order, ids, size, prune=PRUNE):
        """ids: all sentences in a row, each with order-1 START tokens before it and END after it. size: number of token types."""
        bits = BITS[kind]
        raw = {order: count_ngrams(ids, order, bits)}
        for k in range(order - 1, 0, -1):
            keys, counts = raw[k + 1]
            raw[k] = merge(keys & ((1 << bits * k) - 1), counts)
        counts = {order: raw[order][1]}
        for k in range(1, order):  # in how many different contexts was it seen?
            keys, contexts = merge(raw[k + 1][0] & ((1 << bits * k) - 1), np.ones(len(raw[k + 1][0]), np.int32))
            counts[k] = np.where((keys >> bits * (k - 1)) == START, raw[k][1], contexts) if k > 1 else contexts

        def discount(c):
            once, twice = (c == 1).sum(), (c == 2).sum()
            return once / (once + 2 * twice) if once and twice else 0.5

        d = discount(counts[1])
        first = np.zeros(size)
        first[raw[1][0]] = (counts[1] - d) / counts[1].sum()
        first += d * len(counts[1]) / counts[1].sum() / (size - 1)  # an equal small share for every token
        first[START] = 1e-30  # START is never the next token
        model = cls(kind, order, np.log(first).astype(np.float32), [(np.empty(0, np.int64), np.empty(0, np.float32), np.empty(0, np.int64), np.empty(0, np.float32))] * (order - 1))
        tables = []
        for k in range(2, order + 1):
            keys, c = raw.pop(k)[0], counts.pop(k).astype(np.float64)
            context = keys >> bits
            starts = np.flatnonzero(np.r_[True, context[1:] != context[:-1]])
            sizes = np.diff(np.r_[starts, len(keys)])
            total, d = np.add.reduceat(c, starts), discount(c)
            shorter = np.exp(model.score(keys & ((1 << bits * (k - 1)) - 1), k - 1).astype(np.float64))
            p = (c - d) / np.repeat(total, sizes) + np.repeat(d * sizes / total, sizes) * shorter
            keep = c > prune if k >= PRUNE_FROM else np.ones(len(c), bool)
            # What is left after the known n-grams goes to all other tokens, so that everything adds up to 1.
            left = 1 - np.add.reduceat(np.where(keep, p, 0), starts)
            left_shorter = 1 - np.add.reduceat(np.where(keep, shorter, 0), starts)
            used = np.add.reduceat(keep, starts) > 0
            backoff = np.log(np.maximum(left[used], 1e-9) / np.maximum(left_shorter[used], 1e-9))
            tables.append((keys[keep], np.log(p[keep]).astype(np.float32), context[starts][used], backoff.astype(np.float32)))
            model = cls(kind, order, model.first, tables + [tables[-1]] * (order - 1 - len(tables)))
        return model

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("grams", "values", "contexts", "backoffs"):
            for k, table in enumerate(getattr(self, name), 2):
                np.save(folder / f"{name}_{k}.npy", table)
        np.save(folder / "first.npy", self.first)
        (folder / "about.json").write_text(json.dumps({"kind": self.kind, "order": self.order}))

    @classmethod
    def load(cls, folder):
        """The tables stay on disk and are shared by all processes, to save memory."""
        about = json.loads((folder / "about.json").read_text())
        read = lambda name: np.asarray(np.load(folder / f"{name}.npy", mmap_mode="r"))
        return cls(about["kind"], about["order"], read("first"), [tuple(read(f"{n}_{k}") for n in ("grams", "values", "contexts", "backoffs")) for k in range(2, about["order"] + 1)])


class TextModel:
    """An n-gram model together with its tokens, for scoring text step by step."""

    def __init__(self, folder):
        self.model = NGram.load(folder)
        self.kind, self.order, self.bits = self.model.kind, self.model.order, self.model.bits
        self.mask = (1 << self.bits * (self.order - 1)) - 1
        self.cache = {}
        if self.kind == "word":
            words = (folder / "words.txt").read_text(encoding="utf-8").split("\n")
            self.ids = {w: i + 3 for i, w in enumerate(words)}
            # "Unknown" stands for very many words, so one unknown word gets only a small part of its probability.
            self.unknown_share = -np.log(json.loads((folder / "unknown.json").read_text())["types"])
        else:
            self.ids = {c: i + 3 for i, c in enumerate(LETTERS)}

    def start(self):
        return 0  # a context full of START tokens

    def next(self, context, token):
        """(log probability of the token, new context). token is a word or a letter."""
        found = self.cache.get((context, token))
        if found is None:
            i = self.ids.get(token, UNKNOWN)
            key = (context << self.bits) | i
            value = float(self.model.score([key])[0]) + (self.unknown_share if i == UNKNOWN and self.kind == "word" else 0)
            found = self.cache[context, token] = value, key & self.mask
        return found

    def text(self, text):
        """Log probability of a text that may start and stop in the middle of a sentence."""
        context, total = self.start(), 0.0
        for token in text.split() if self.kind == "word" else text:
            value, context = self.next(context, token)
            total += value
        return total


def folder_of(kind, share=1.0):
    return MODELS / f"{kind}_ngram_{share:g}"


def main(kind, order, share):
    lines = (DATA / "lm_text.txt").read_text(encoding="utf-8").split("\n")[:-1]
    lines = lines if share == 1 else np.random.default_rng(0).choice(np.array(lines, object), int(len(lines) * share), replace=False).tolist()
    folder = folder_of(kind, share)
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "word":
        counts = Counter()
        for line in lines:
            counts.update(line.split())
        words = [w for w, c in counts.most_common() if c >= MIN_WORD_COUNT]
        ids, size = {w: i + 3 for i, w in enumerate(words)}, len(words) + 3
        (folder / "words.txt").write_text("\n".join(words), encoding="utf-8")
        (folder / "counts.txt").write_text("\n".join(str(counts[w]) for w in words))
        (folder / "unknown.json").write_text(json.dumps({"types": len(counts) - len(words)}))
        length = sum(counts.values()) + order * len(lines)
        del counts
    else:
        ids, size = {c: i + 3 for i, c in enumerate(LETTERS)}, len(LETTERS) + 3
        length = sum(map(len, lines)) + order * len(lines)
    stream, at = np.zeros(length, np.int32), 0
    for line in lines:
        tokens = [ids.get(t, UNKNOWN) for t in (line.split() if kind == "word" else line)]
        at += order - 1
        stream[at : at + len(tokens)] = tokens
        stream[at + len(tokens)] = END
        at += len(tokens) + 1
    del lines
    model = NGram.train(kind, order, stream, size)
    model.save(folder)
    print(f"{kind} {order}-gram, {share:.0%} of the text: {length / 1e6:.0f}M tokens, {size} token types, n-grams kept: {[len(g) for g in model.grams]}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
