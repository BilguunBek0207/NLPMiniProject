"""Day 5: freeze the final system on dev, then test every method once on the old test clips and on the new recordings.

Run:  .venv/Scripts/python src/final.py dev      chooses the name bonus and the GPT weights for the new search -> results/final_weights.json
      .venv/Scripts/python src/final.py test     once, after results/final_weights.json is committed: every method on both test parts
The new search is letter n-gram + LSTM (day 4). Its GPT weights and the name bonus (day 3) were chosen for the old search, so
they are chosen again here, on the old dev clips. Nothing is chosen on a test part.
"""
import json
import sys
import time
from dataclasses import asdict, replace
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

import neural_search
import search
from beam import Weights
from common import DATA, RESULTS, read_clips, read_probabilities
from name_list import read_names
from score_new import tables as new_tables
from score_new import whole_errors
from text_errors import bootstrap_rate, count_errors, count_totals, interval, match_words, pick_groups

SEARCH, BONUSES = "char_neural", (0, 2, 4, 6, 8)
GRID = list(product((0, 0.25, 0.5, 0.75, 1), np.arange(0, 1.01, 0.1).round(2), np.arange(-1, 5.1, 0.5)))  # (n-gram, GPT, length), as in methods.py
WEIGHTS, GPT_CACHE = RESULTS / "final_weights.json", DATA / "final_gpt.parquet"
LABELS = {"greedy": "Greedy (no language model)", "both": "Beam + both n-grams", "gpt": "Both n-grams + GPT (old best)", "lstm": "Beam + letter n-gram + LSTM",
          "lstm_gpt": "Letter n-gram + LSTM + GPT", "final": "Letter n-gram + LSTM + GPT + name list"}
QUESTIONS = [("Does the LSTM make the search better?", "lstm", "both"), ("Does the GPT still help after the LSTM?", "lstm_gpt", "lstm"),
             ("Does the name list help?", "final", "lstm_gpt"), ("Is the final system better than the old best?", "final", "gpt")]


def run_search(pool, probabilities, weights):
    found = pool.map(neural_search.decode_one, [(SEARCH, weights, p, search.WIDTH, search.KEEP) for p in probabilities], chunksize=5)
    return pd.DataFrame([(i, rank, *r) for i, (result, _) in enumerate(found) for rank, r in enumerate(result)], columns=["clip", "rank", "text", "sound", "total"])


def add_gpt(tables):
    """GPT points of every candidate, as in src/gpt.py. Sentences that were scored before are read from the saved tables."""
    known = {}
    for file in (DATA / "candidates_gpt.parquet", DATA / "new_candidates.parquet", GPT_CACHE):
        if file.exists():
            saved = pd.read_parquet(file, columns=["text", "gpt"]).drop_duplicates("text")
            known.update(zip(saved.text, saved.gpt))
    new = sorted({t for table in tables for t in table.text} - known.keys())
    if new:
        from gpt import GPT, as_written, without_last_word  # here, because the search processes must not load it

        scores = GPT().score([as_written(without_last_word(t)) for t in new])
        known.update(zip(new, scores))
        old = pd.read_parquet(GPT_CACHE) if GPT_CACHE.exists() else None
        pd.concat([old, pd.DataFrame({"text": new, "gpt": scores})]).to_parquet(GPT_CACHE, index=False)
    print(f"{len(new)} new sentences scored by the GPT", flush=True)
    for table in tables:
        table["gpt"] = table.text.map(known)


class Grid:
    """The candidates of one search as arrays with one row per clip and one column per rank."""

    def __init__(self, table, clips, bonus, names):
        shape = (len(clips), table["rank"].max() + 1)
        unique = table.text.drop_duplicates()
        count = table.text.map(dict(zip(unique, (sum(w in names for w in t.split()[:-1]) for t in unique))))  # the last word gets no bonus in the search
        points = bonus * count
        values = {"sound": table.sound, "ngram": table.total - table.sound - points, "points": points, "gpt": table.gpt, "length": table.text.str.count(" ") + (table.text != "")}
        row, column = table["clip"].to_numpy(int), table["rank"].to_numpy(int)
        self.text = np.full(shape, "", object)
        self.text[row, column] = table.text.to_numpy()
        for name, v in values.items():
            grid = np.full(shape, -np.inf if name == "sound" else 0.0)
            grid[row, column] = np.asarray(v, float)
            setattr(self, name, grid)

    def choose(self, ngram, gpt, length):
        columns = (self.sound + ngram * self.ngram + self.points + gpt * self.gpt + length * self.length).argmax(1)
        return self.text[np.arange(len(columns)), columns]


def tune(grid, clips):
    """Lowest dev WER, then the fewest wrong letters."""
    table = pd.DataFrame({"clip": np.repeat(np.arange(grid.text.shape[0]), grid.text.shape[1]), "text": grid.text.ravel()})
    chars, words = (e.reshape(grid.text.shape) for e in count_errors(clips.truth.to_numpy()[table["clip"]], table.text))
    best = None
    for w in GRID:
        columns = (grid.sound + w[0] * grid.ngram + grid.points + w[1] * grid.gpt + w[2] * grid.length).argmax(1)
        found = words[np.arange(len(columns)), columns].sum(), chars[np.arange(len(columns)), columns].sum()
        if best is None or found < best[0]:
            best = found, w
    return {"ngram": float(best[1][0]), "gpt": float(best[1][1]), "length": float(best[1][2])}, best[0]


def dev():
    start, clips, names = time.perf_counter(), read_clips("dev"), read_names()
    probabilities, base = read_probabilities(clips.clip_id), Weights(**json.loads(neural_search.WEIGHT_FILE.read_text())[SEARCH])
    saved = pd.read_parquet(DATA / "neural_candidates.parquet")
    saved = saved[(saved.system == SEARCH) & (saved.weights == json.dumps(asdict(base))) & saved.clip_id.isin(clips.clip_id)]
    found = {0: saved.assign(clip=saved.clip_id.map({c: i for i, c in enumerate(clips.clip_id)}))[["clip", "rank", "text", "sound", "total"]]}  # searched on day 4
    with Pool(neural_search.PROCESSES, neural_search.load_models) as pool:
        for bonus in BONUSES[1:]:
            found[bonus] = run_search(pool, probabilities, replace(base, name=bonus))
            print(f"bonus {bonus}: searched, {time.perf_counter() - start:.0f} s", flush=True)
    add_gpt(list(found.values()))
    words, rows = count_totals(clips.truth)[1].sum(), []
    for bonus, table in found.items():
        grid = Grid(table, clips, bonus, names)
        w, (wrong_words, wrong_letters) = tune(grid, clips)
        rows.append({"bonus": bonus, "search WER": count_errors(clips.truth, grid.text[:, 0])[1].sum() / words * 100, **w, "WER with GPT": wrong_words / words * 100, "wrong letters": wrong_letters})
    rows = pd.DataFrame(rows)
    rows.round(3).to_csv(RESULTS / "final_dev.csv", index=False)
    best = rows.sort_values(["WER with GPT", "wrong letters", "bonus"]).iloc[0]
    pick = lambda r: {k: r[k] for k in ("ngram", "gpt", "length")}
    WEIGHTS.write_text(json.dumps({"search": asdict(base), "gpt": pick(rows.iloc[0]), "name bonus": float(best.bonus), "gpt with names": pick(best)}, indent=2))
    print(rows.round(3).to_string(index=False), f"chosen: bonus {best.bonus}", f"{time.perf_counter() - start:.0f} s", sep="\n")


def answers(pool, probabilities, frozen, names):
    """The three new methods for a list of clips."""
    base = Weights(**frozen["search"])
    plain = run_search(pool, probabilities, base)
    with_names = run_search(pool, probabilities, replace(base, name=frozen["name bonus"])) if frozen["name bonus"] else plain
    return plain, with_names


def old_test(out, clips):
    """Scored like src/evaluate.py: the middle of each clip, ranges by drawing talks again."""
    words, chars = count_totals(clips.truth)[1], count_totals(clips.truth)[0]
    errors, draws = {m: count_errors(clips.truth, out[m]) for m in LABELS}, pick_groups(clips.talk)
    redraw = lambda m: bootstrap_rate(errors[m][1], words, draws) * 100
    rows = []
    for m, label in LABELS.items():
        low, high = interval(redraw(m))
        rows.append({"method": label, "WER": errors[m][1].sum() / words.sum() * 100, "WER low": low, "WER high": high, "CER": errors[m][0].sum() / chars.sum() * 100}
                    | {f"{s} WER": errors[m][1][(clips.source == s).to_numpy()].sum() / words[(clips.source == s).to_numpy()].sum() * 100 for s in sorted(set(clips.source))})
    return pd.DataFrame(rows), compare_methods(errors, words, redraw)


def compare_methods(errors, words, redraw):
    rows = []
    for question, m, base in QUESTIONS:
        low, high = interval(redraw(m) - redraw(base))
        rows.append({"question": question, "method": LABELS[m], "compared with": LABELS[base], "WER change": (errors[m][1].sum() - errors[base][1].sum()) / words.sum() * 100,
                     "low": low, "high": high, "answer": "yes" if high < 0 else "no, it is worse" if low > 0 else "not clear"})
    return pd.DataFrame(rows)


def name_table(out):
    """Wrong names (marked by hand) and other words in the new sentences."""
    marked = [w in set(n.replace("|", " ").split()) for t, n in zip(out.truth, out.names) for w in t.split()]
    rows = []
    for m, label in LABELS.items():
        right = [a == b for t, h in zip(out.truth, out[m]) for a, b in match_words(t.split(), h.split())]
        rows.append({"method": label, "names: % wrong": 100 - 100 * np.mean([r for r, n in zip(right, marked) if n]), "other words: % wrong": 100 - 100 * np.mean([r for r, n in zip(right, marked) if not n])})
    return pd.DataFrame(rows), sum(marked)


def examples(out, count=5, seed=42):
    """Sentences that the final system fixed and broke, compared with the old best."""
    old, new = (whole_errors(out.truth, out[m])["WER"][0] for m in ("gpt", "final"))
    rng, lines = np.random.default_rng(seed), [f"New recordings: the final system has fewer wrong words in {(new < old).sum()} sentences and more in {(new > old).sum()} of {len(out)}."]
    for title, chosen in (("Fixed", new < old), ("Broken", new > old)):
        rows = np.flatnonzero(chosen)
        lines.append(f"\n## {title} ({len(rows)} sentences, {min(count, len(rows))} random examples)")
        for i in sorted(rng.choice(rows, min(count, len(rows)), replace=False)):
            lines += [f"  correct:   {out.truth[i]}", f"  old best:  {out.gpt[i]}", f"  final:     {out.final[i]}", ""]
    return "\n".join(lines)


def test():
    if not WEIGHTS.exists():
        raise SystemExit("Run `src/final.py dev` first, and commit results/final_weights.json before the test.")
    start, frozen, names = time.perf_counter(), json.loads(WEIGHTS.read_text()), read_names()
    clips = read_clips("test")
    old = pd.read_csv(DATA / "outputs.csv", keep_default_na=False).set_index("clip_id").loc[clips.clip_id, ["greedy", "both", "gpt"]].reset_index()
    split = json.loads((RESULTS / "new_split.json").read_text())
    new = pd.read_csv(DATA / "new_outputs.csv", keep_default_na=False)
    new = new[new.reader.isin(split["test"])].reset_index(drop=True)
    with np.load(DATA / "new_probabilities.npz") as saved:
        new_probabilities = [saved[f].astype(np.float32) for f in new.file]
    with Pool(neural_search.PROCESSES, neural_search.load_models) as pool:
        found = {"old": answers(pool, read_probabilities(clips.clip_id), frozen, names), "new": answers(pool, new_probabilities, frozen, names)}
    print(f"searched, {time.perf_counter() - start:.0f} s", flush=True)
    add_gpt([t for pair in found.values() for t in pair])
    for part, out, truth in (("old", old, clips.truth), ("new", new, new.truth)):
        plain, with_names = found[part]
        out["lstm"] = Grid(plain, truth, 0, names).text[:, 0]
        out["lstm_gpt"] = Grid(plain, truth, 0, names).choose(**frozen["gpt"])
        out["final"] = Grid(with_names, truth, frozen["name bonus"], names).choose(**frozen["gpt with names"])
        out.to_csv(DATA / f"final_outputs_{part}.csv", index=False)
    results, comparisons = old_test(old, clips)
    rates, changes = new_tables(new, list(LABELS), [(m, b) for _, m, b in QUESTIONS], LABELS)
    named, count = name_table(new)
    files = {"final_old_test": results, "final_old_comparisons": comparisons, "final_new_test": rates, "final_new_comparisons": changes, "final_new_names": named}
    for name, table in files.items():
        table.round(2).to_csv(RESULTS / f"{name}.csv", index=False)
    (RESULTS / "final_examples.txt").write_text(examples(new), encoding="utf-8")
    print(f"Old test, {len(clips)} clips:", results.round(2).to_string(index=False), comparisons.round(2).to_string(index=False),
          f"New recordings, readers {split['test']}:", rates[rates.clips == "all"].round(2).to_string(index=False), changes[changes.clips == "all"].round(2).to_string(index=False),
          f"Names ({count} name words):", named.round(1).to_string(index=False), f"{time.perf_counter() - start:.0f} s", sep="\n\n")


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
