"""Step 4: the final sentence of every method for every clip. All weights are chosen on dev.

Run:  .venv/Scripts/python src/methods.py      Writes data/outputs.csv, results/rescoring_weights.json and results/dev_methods.csv
"""
import json
from itertools import product

import numpy as np
import pandas as pd

from beam import greedy
from common import DATA, RESULTS, read_clips, read_probabilities
from ngram import LETTERS, folder_of
from text_errors import count_errors, count_totals

NAMES = {
    "greedy": "Greedy (no language model)",
    "spelling": "Greedy + spelling dictionary",
    "beam": "Beam search, no language model",
    "char": "Beam + letter n-gram",
    "word": "Beam + word n-gram",
    "both": "Beam + both n-grams",
    "beam_gpt": "Beam + GPT, no n-gram",
    "gpt": "Best n-gram + GPT",
    "gpt_context": "Best n-gram + GPT + earlier sentences",
}


def spelling_fixer():
    """The classic spelling corrector: if a word is unknown, take the most frequent known word that is one letter away."""
    folder = folder_of("word")
    words = (folder / "words.txt").read_text(encoding="utf-8").split("\n")
    count = dict(zip(words, map(int, (folder / "counts.txt").read_text().split())))

    def fix(word):
        if word in count:
            return word
        parts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        near = {a + b[1:] for a, b in parts if b} | {a + c + b[1:] for a, b in parts if b for c in LETTERS[1:]} | {a + c + b for a, b in parts for c in LETTERS[1:]}
        return max(near & count.keys(), key=lambda w: (count[w], w), default=word)  # equally frequent: the last in the alphabet, so that every run gives the same

    return lambda text: " ".join(map(fix, text.split()))


class Candidates:
    """The candidates of one system as a table with one row per clip and one column per rank."""

    def __init__(self, table, clips):
        self.clips = clips
        row, column = table.clip_id.map({c: i for i, c in enumerate(clips.clip_id)}).to_numpy(), table["rank"].to_numpy()
        self.text = np.full((len(clips), column.max() + 1), "", object)
        self.text[row, column] = table.text
        truth = clips.truth.to_numpy()[row]
        numbers = {"sound": table.sound, "ngram": table.total - table.sound, "gpt": table.gpt, "gpt_plain": table.gpt_plain, "gpt_context": table.gpt_context,
                   "length": table.text.str.count(" ") + (table.text != ""), "char_errors": count_errors(truth, table.text)[0], "word_errors": count_errors(truth, table.text)[1]}
        for name, values in numbers.items():
            grid = np.full(self.text.shape, -np.inf if name == "sound" else 0.0)
            grid[row, column] = np.nan_to_num(np.asarray(values, float))
            setattr(self, name, grid)

    def choose(self, ngram=1.0, gpt=0.0, length=0.0, kind="gpt"):
        """Column of the winning candidate of every clip."""
        return (self.sound + ngram * self.ngram + gpt * getattr(self, kind) + length * self.length).argmax(1)

    def pick(self, grid, columns):
        return grid[np.arange(len(columns)), columns]

    def tune(self, kind, use_ngram=True):
        """Try all weights on dev and keep the ones with the lowest WER (then CER)."""
        dev, best = (self.clips.split == "dev").to_numpy(), None
        for ngram, gpt, length in product((0, 0.25, 0.5, 0.75, 1) if use_ngram else (0,), np.arange(0, 1.01, 0.1).round(2), np.arange(-1, 5.1, 0.5)):
            columns = self.choose(ngram, gpt, length, kind)
            errors = self.pick(self.word_errors, columns)[dev].sum(), self.pick(self.char_errors, columns)[dev].sum()
            if best is None or errors < best[0]:
                best = errors, {"ngram": float(ngram), "gpt": float(gpt), "length": float(length)}
        return best[1]


def main():
    clips = read_clips()
    table = pd.read_parquet(DATA / "candidates_gpt.parquet")
    systems = {s: Candidates(rows, clips) for s, rows in table.groupby("system")}
    out = clips[["clip_id"]].copy()
    out["greedy"] = [greedy(p) for p in read_probabilities(clips.clip_id)]
    out["spelling"] = out.greedy.map(spelling_fixer())
    for method, system in (("beam", "none"), ("char", "char"), ("word", "word"), ("both", "both")):
        out[method] = systems[system].text[:, 0]
    dev, (chars, words) = clips.split == "dev", map(np.array, count_totals(clips.truth))
    wer = lambda texts: count_errors(clips.truth[dev], texts[dev])[1].sum() / words[dev].sum() * 100
    best = min(("char", "word", "both"), key=lambda m: wer(out[m]))
    weights = {"best n-gram": best, "beam_gpt": systems["none"].tune("gpt", use_ngram=False), "gpt": systems[best].tune("gpt"), "gpt_context": systems[best].tune("gpt_context")}
    for method, system, kind in (("beam_gpt", "none", "gpt"), ("gpt", best, "gpt"), ("gpt_context", best, "gpt_context")):
        out[method] = systems[system].pick(systems[system].text, systems[system].choose(**weights[method], kind=kind))
    for method, system in (("beam", "none"), ("ngram", best)):  # the best candidate that a perfect judge could pick
        out[f"perfect_{method}"] = systems[system].pick(systems[system].text, (systems[system].word_errors + systems[system].char_errors / 1000 + np.isinf(systems[system].sound) * 1e6).argmin(1))
    out.to_csv(DATA / "outputs.csv", index=False)
    (RESULTS / "rescoring_weights.json").write_text(json.dumps(weights, indent=2))
    # Did a capital at the start help the GPT? Only for our information.
    plain = systems[best].tune("gpt_plain")
    columns = systems[best].choose(**plain, kind="gpt_plain")
    print("GPT without a capital at the start, dev WER:", round(wer(pd.Series(systems[best].pick(systems[best].text, columns))), 2))
    rows = pd.DataFrame([{"method": NAMES.get(m, m), "dev WER": wer(out[m]), "dev CER": count_errors(clips.truth[dev], out[m][dev])[0].sum() / chars[dev].sum() * 100} for m in out.columns[1:]]).round(2)
    rows.to_csv(RESULTS / "dev_methods.csv", index=False)
    print(json.dumps(weights), rows.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
