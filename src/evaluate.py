"""Step 5: compare all methods on the test set.

Run:  .venv/Scripts/python src/evaluate.py      Writes results/test_results.csv, test_by_source.csv and test_comparisons.csv
"""
import numpy as np
import pandas as pd

from common import DATA, RESULTS, read_clips
from methods import NAMES
from text_errors import bootstrap_rate, count_errors, count_totals, interval, pick_groups

QUESTIONS = [  # (question, method, compared with)
    ("Does a spelling dictionary help?", "spelling", "greedy"),
    ("Does beam search alone help?", "beam", "greedy"),
    ("Does a letter n-gram help?", "char", "beam"),
    ("Does a word n-gram help?", "word", "beam"),
    ("Is the word n-gram better than the letter n-gram?", "word", "char"),
    ("Are both n-grams better than the word n-gram?", "both", "word"),
    ("Does the GPT help without an n-gram?", "beam_gpt", "beam"),
    ("Does the GPT help after the best n-gram?", "gpt", "BEST"),
    ("Do earlier sentences help the GPT?", "gpt_context", "gpt"),
]


def load(split="test"):
    clips = read_clips(split)
    out = pd.read_csv(DATA / "outputs.csv", keep_default_na=False).set_index("clip_id").loc[clips.clip_id].reset_index()
    return clips, out


def main():
    import json

    best = json.loads((RESULTS / "rescoring_weights.json").read_text())["best n-gram"]
    clips, out = load()
    chars, words = count_totals(clips.truth)
    errors = {m: count_errors(clips.truth, out[m]) for m in out.columns[1:]}
    draws = pick_groups(clips.talk)
    rate = lambda m, i, keep=1: (errors[m][i] * keep).sum() / ((chars, words)[i] * keep).sum() * 100
    redraw = lambda m, i: bootstrap_rate(errors[m][i], (chars, words)[i], draws) * 100
    names = NAMES | {"perfect_beam": "Perfect choice from 50 candidates, no language model", "perfect_ngram": "Perfect choice from 50 candidates, best n-gram"}

    rows = []
    for m, name in names.items():
        low, high = interval(redraw(m, 1))
        rows.append({"method": name, "WER": rate(m, 1), "WER low": low, "WER high": high, "CER": rate(m, 0), "clips without error": (errors[m][1] == 0).mean() * 100})
    results = pd.DataFrame(rows).round(2)
    results.to_csv(RESULTS / "test_results.csv", index=False)

    by_source = pd.DataFrame([{"method": name} | {f"{s} {n}": rate(m, i, (clips.source == s).to_numpy()) for s in sorted(set(clips.source)) for i, n in ((1, "WER"), (0, "CER"))} for m, name in names.items()]).round(2)
    by_source.to_csv(RESULTS / "test_by_source.csv", index=False)

    rows = []
    for question, m, base in QUESTIONS:
        base = best if base == "BEST" else base
        low, high = interval(redraw(m, 1) - redraw(base, 1))
        rows.append({"question": question, "method": m, "compared with": base, "WER change": rate(m, 1) - rate(base, 1), "low": low, "high": high,
                     "answer": "yes" if high < 0 else "no, it is worse" if low > 0 else "not clear"})
    comparisons = pd.DataFrame(rows).round(2)
    comparisons.to_csv(RESULTS / "test_comparisons.csv", index=False)
    print(f"{len(clips)} clips, {words.sum()} scored words, {clips.talk.nunique()} talks", results.to_string(index=False), by_source.to_string(index=False), comparisons.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
