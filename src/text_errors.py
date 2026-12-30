"""Compare what a method wrote with the correct text. Based on an earlier project of mine, with word details added.

CER = wrong characters / characters in the correct text. WER is the same with words.
"""
import unicodedata
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein


def clean(text):
    """Small letters, no punctuation, single spaces."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " if c in "-–—" else "" for c in text).split())


CUT_START, CUT_END = 1, 3


def middle(truth):
    """The part of the correct text that we score.

    The clips were cut automatically, often in the middle of a word, and the last words of the text are often not
    in the sound at all. No method can get those right, so the first word and the last three words are not scored.
    """
    return " ".join(truth.split()[CUT_START:-CUT_END])


@lru_cache(maxsize=2_000_000)
def match_middle(truth, heard):
    """(wrong characters, wrong words, part of `heard` that belongs to the middle of `truth`).

    The part is the one with the fewest wrong words, then the fewest wrong characters."""
    truth, heard = middle(truth).split(), heard.split()
    text, best = " ".join(truth), None
    for start in range(min(CUT_START + 2, len(heard)) + 1):
        for end in range(max(start, len(heard) - CUT_END - 2), len(heard) + 1):
            part = heard[start:end]
            words = Levenshtein.distance(truth, part)
            if best is None or words <= best[1]:
                joined = " ".join(part)
                found = Levenshtein.distance(text, joined), words, joined
                if best is None or (found[1], found[0]) < (best[1], best[0]):
                    best = found
    return best


def count_errors(truth, heard):
    """Wrong characters and words for each clip, as two arrays."""
    found = [match_middle(t, h) for t, h in zip(truth, heard)]
    return np.array([f[0] for f in found]), np.array([f[1] for f in found])


def count_totals(truth):
    """Characters and words that are scored, for each clip, as two arrays."""
    parts = [middle(t) for t in truth]
    return np.array([len(p) for p in parts]), np.array([len(p.split()) for p in parts])


def pick_groups(groups, repeats=1000, seed=42):
    """How often each group is drawn in each repeat. All methods share the draws, so differences are fair."""
    names, index = np.unique(groups, return_inverse=True)
    return index, np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), repeats)


def bootstrap_rate(errors, totals, draws):
    """Error rate on many random re-draws of the groups (here: recording sessions)."""
    index, picks = draws
    return picks @ np.bincount(index, errors) / (picks @ np.bincount(index, totals))


def interval(values, level=0.95):
    """Middle 95% of the bootstrap values."""
    return tuple(np.quantile(values, [(1 - level) / 2, (1 + level) / 2]))


def word_pairs(truth, heard):
    """Match each correct word with what was heard: (correct word, heard word or None if it does not match one word)."""
    return match_words(middle(truth).split(), match_middle(truth, heard)[2].split())


def match_words(truth, heard):
    """The same for two lists of words, without cutting anything off."""
    pairs = [(w, None) for w in truth]
    for op in Levenshtein.opcodes(truth, heard):
        if op.tag in ("equal", "replace"):
            for i, j in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)):
                pairs[i] = (truth[i], heard[j])
    return pairs
