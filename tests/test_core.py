"""Check the parts written from scratch against slow but obviously correct versions.

Run:  .venv/Scripts/python -m pytest -q tests
"""
import sys
from itertools import groupby, product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import beam as beam_module
from beam import Beam, Weights, greedy
from ngram import BITS, END, LETTERS, NGram, TextModel
from text_errors import clean, count_errors, count_totals, word_pairs


def small_model(prune, order=3, tokens=6):
    rng, stream = np.random.default_rng(1), []
    for _ in range(400):
        sentence = [int(rng.integers(3, 3 + tokens))]
        while rng.random() < 0.8:  # each token depends on the last one
            sentence.append(3 + (sentence[-1] - 3 + int(rng.integers(0, 3))) % tokens)
        stream += [0] * (order - 1) + sentence + [END]
    return NGram.train("char", order, np.array(stream), tokens + 3, prune), stream


@pytest.mark.parametrize("prune", [0, 1, 3])
def test_probabilities_add_up_to_one(prune):
    model, _ = small_model(prune)
    bits = BITS["char"]
    for a, b in product(range(9), range(9)):  # also contexts never seen
        keys = [(a << 2 * bits) | (b << bits) | w for w in range(1, 9)]
        assert np.exp(model.score(keys).astype(float)).sum() == pytest.approx(1, abs=1e-4)


def test_counts_match_simple_counting():
    model, stream = small_model(0)
    seen = {tuple(stream[i - 2 : i + 1]) for i in range(2, len(stream)) if stream[i] != 0}
    bits = BITS["char"]
    assert {(k >> 2 * bits, k >> bits & 63, k & 63) for k in model.grams[1].tolist()} == seen


def test_learned_model_beats_uniform():
    model, stream = small_model(0)
    bits = BITS["char"]
    keys = [(stream[i - 2] << 2 * bits) | (stream[i - 1] << bits) | stream[i] for i in range(2, len(stream)) if stream[i] != 0]
    assert model.score(keys).mean() > -np.log(7)


def collapse(path):
    return "".join(LETTERS[k - 1] for k, _ in groupby(path) if k)


def test_beam_search_finds_the_same_as_trying_every_path(monkeypatch):
    monkeypatch.setattr(beam_module, "MIN_LETTER", -100)
    rng = np.random.default_rng(3)
    for _ in range(5):
        p = np.full((5, len(LETTERS) + 1), 1e-12)
        p[:, :4] = rng.dirichlet(np.ones(4), 5)  # blank, space and two letters
        truth = {}
        for path in product(range(4), repeat=5):
            text = " ".join(collapse(path).split())
            # The search never writes a space at the start or twice, so those paths are not counted.
            raw = collapse(path)
            if raw.startswith(" ") or "  " in raw:
                continue
            truth[text] = truth.get(text, 0) + np.prod([p[t, k] for t, k in enumerate(path)])
        found = {t: np.exp(s) for t, s, _ in Beam(width=10_000)(np.log(p)) if set(t) <= set(" аб")}
        for text, value in truth.items():
            assert found[text] == pytest.approx(value, rel=1e-3)


def test_greedy_removes_repeats_and_blanks():
    p = np.full((6, len(LETTERS) + 1), -9.0)
    for t, k in enumerate([2, 2, 0, 2, 1, 3]):
        p[t, k] = -0.1
    assert greedy(p) == "аа б"


class Likes:
    """A pretend language model that likes one word."""

    def start(self):
        return 0

    def next(self, context, token):
        return (0.0 if token == "ба" else -5.0), 0


def test_language_model_can_change_the_answer():
    p = np.full((4, len(LETTERS) + 1), -20.0)
    p[0, 3], p[1, 2], p[1, 3 + 11], p[2, 1], p[3, 3] = -0.1, -1.2, -0.4, -0.1, -0.1  # "а" is only second best
    assert greedy(p) == "бл б"
    assert Beam(Weights(word=1), word=Likes())(p)[0][0] == "ба б"


def test_search_adds_the_same_points_as_scoring_the_whole_text(tmp_path):
    lines, order = ["ам аб", "аб аб ам", "ам"] * 5, 3
    ids = {c: i + 3 for i, c in enumerate(LETTERS)}
    stream = [t for line in lines for t in [0, 0, *(ids[c] for c in line), END]]
    NGram.train("char", order, np.array(stream), len(LETTERS) + 3).save(tmp_path)
    model = TextModel(tmp_path)
    p = np.log(np.random.default_rng(0).dirichlet(np.ones(len(LETTERS) + 1), 6))
    for text, sound, total in Beam(Weights(char=0.7, length=0.3), char=model)(p):
        if text:
            assert total == pytest.approx(sound + 0.7 * model.text(text) + 0.3 * text.count(" "), abs=1e-4)


def test_errors():
    assert clean("Сайн, байна уу?") == "сайн байна уу"
    chars, words = count_errors(["за сайн байна уу бүх хүмүүс ээ"], ["сайн байн уу бү"])
    assert (chars[0], words[0]) == (1, 1)
    assert count_totals(["за сайн байна уу бүх хүмүүс ээ"])[1][0] == 3  # the first and the last three words are not scored
    assert word_pairs("х а б в х х х", "а в") == [("а", "а"), ("б", None), ("в", "в")]


def test_lstm_in_the_beam_gives_the_same_points_as_reading_the_text():
    import torch

    from neural import LetterNet, Scorer, score_texts

    torch.manual_seed(0)
    model = LetterNet().eval()
    rng = np.random.default_rng(5)
    p = np.log(rng.dirichlet(np.full(len(LETTERS) + 1, 0.3), 30))
    plain = Beam(Weights(), width=8)(p)
    assert Beam(Weights(), width=8, neural=Scorer(model, "cpu"))(p) == plain  # weight 0: nothing changes
    found = Beam(Weights(neural=1), width=8, neural=Scorer(model, "cpu"))(p)
    texts = [t for t, _, _ in found[:5]]
    assert np.allclose([total - sound for _, sound, total in found[:5]], score_texts(model, texts, device="cpu"), atol=1e-3)
