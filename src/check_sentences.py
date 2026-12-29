"""Check the new sentences for the recordings, and divide them among the readers.

Run:  .venv/Scripts/python src/check_sentences.py      Writes sentences/reading_list.csv
A name is written in [brackets], so that names can be scored apart from other words. The reader does not see the brackets.
No sentence may share WINDOW words in a row with the text of the n-gram models. If it did, the models would have seen the answer.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

from common import DATA, ROOT, read_clips
from prepare_text import MONGOLIAN, WINDOW, windows
from text_errors import clean

FOLDER = ROOT / "sentences"
COUNTS = {"everyday": 160, "news": 120, "names": 120}
READERS = 10
NAME = re.compile(r"\[([^\]]+)\]")


def names_in(line):
    return "|".join(clean(n) for n in NAME.findall(line))


def read_sentences():
    rows = []
    for kind in COUNTS:
        for line in (FOLDER / f"{kind}.txt").read_text(encoding="utf-8").splitlines():
            shown = NAME.sub(r"\1", line).strip()
            rows.append({"kind": kind, "sentence": shown, "marked": line.strip(), "truth": clean(shown), "names": names_in(line)})
    return pd.DataFrame(rows)


def problems(table):
    """Everything that is wrong with the sentences themselves, as a list of texts."""
    found = [f"{kind}: {(table.kind == kind).sum()} sentences, not {n}" for kind, n in COUNTS.items() if (table.kind == kind).sum() != n]
    for row in table.itertuples():
        length = len(row.truth.split())
        if not MONGOLIAN.fullmatch(row.truth):
            found.append(f"other letters or digits: {row.sentence}")
        if not 4 <= length <= 14:
            found.append(f"{length} words: {row.sentence}")
        if "[" in row.sentence or "]" in row.sentence or (row.kind == "names") != bool(row.names):
            found.append(f"names are not marked correctly: {row.sentence}")
    return found + [f"twice: {t}" for t, n in Counter(table.truth).items() if n > 1]


def shared(table, lines):
    """Sentences that have WINDOW words in a row, or the whole sentence, in common with `lines`."""
    parts = {}
    for truth in table.truth:
        for part in windows(truth) or {truth}:
            parts.setdefault(part, set()).add(truth)
    short, found = {p for p in parts if len(p.split()) < WINDOW}, {}
    for line in lines:
        for part in windows(line) & parts.keys():
            found[part] = line
        for part in short:
            if part in line and f" {part} " in f" {line} ":
                found[part] = line
    return found


def deal(table):
    """Every reader gets different sentences: 16 everyday, 12 news and 12 with names, half of each in the quiet part and half in the noisy part."""
    rng, rows = np.random.default_rng(42), []
    for kind, group in table.groupby("kind", sort=False):
        each = COUNTS[kind] // READERS
        for at, i in enumerate(rng.permutation(group.index)):
            rows.append((i, at // each + 1, "quiet" if at % each < each // 2 else "noisy"))
    out = table.join(pd.DataFrame(rows, columns=["i", "reader", "part"]).set_index("i"))
    out = out.sample(frac=1, random_state=42)  # mix the kinds
    out = out.sort_values(["reader", "part"], ascending=[True, False], kind="stable")
    out["number"] = out.groupby(["reader", "part"]).cumcount() + 1
    return out[["reader", "part", "number", "kind", "sentence", "marked", "truth", "names"]]


def main():
    table = read_sentences()
    found = problems(table)
    with open(DATA / "lm_text.txt", encoding="utf-8") as file:
        found += [f"in the n-gram text: {part}" for part in shared(table, map(str.rstrip, file))]
    found += [f"in the old test speech: {part}" for part in shared(table, read_clips().truth)]
    if found:
        raise SystemExit("\n".join(found))
    out = deal(table)
    out.to_csv(FOLDER / "reading_list.csv", index=False)
    words, known = [w for t in table.truth for w in t.split()], set((ROOT / "models/word_ngram_1/words.txt").read_text(encoding="utf-8").split("\n"))
    names = [w for n in table.names if n for part in n.split("|") for w in part.split()]
    print(f"{len(table)} sentences are fine: {len(words)} words, {len(names)} of them names")
    print(f"not in the word list of the word n-gram: {np.mean([w not in known for w in words]):.1%} of all words, {np.mean([w not in known for w in names]):.1%} of the names")


if __name__ == "__main__":
    main()
