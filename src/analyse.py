"""Step 6: why is one method better than another? Small experiments that test one reason at a time.

Run:  .venv/Scripts/python src/analyse.py why          results/why_*.csv and results/examples.txt (test set)
      .venv/Scripts/python src/analyse.py timing      results/why_timing.csv and why_beam_width.csv (test set)
      .venv/Scripts/python src/analyse.py text_size     results/why_text_size.csv (dev set; train the small models first)
"""
import json
import sys
from dataclasses import astuple
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

import search
from common import DATA, RESULTS, read_clips, read_probabilities
from evaluate import load
from methods import NAMES, Candidates
from ngram import TextModel, folder_of
from text_errors import count_errors, count_totals, match_middle, middle, word_pairs

VOWELS = set("аэиоуөүяеёюыий")
SHARES = (0.01, 0.1, 1.0)


def fixed_and_broken(clips, out, best):
    """A language model fixes some words but also breaks words that were already right."""
    base = [word_pairs(t, h) for t, h in zip(clips.truth, out.greedy)]
    total, rows = sum(map(len, base)), []
    for m in NAMES:
        new = [word_pairs(t, h) for t, h in zip(clips.truth, out[m])]
        pairs = [(a[0] == a[1], b[0] == b[1]) for x, y in zip(base, new) for a, b in zip(x, y)]
        rows.append({"method": NAMES[m], "fixed": sum(not a and b for a, b in pairs), "broken": sum(a and not b for a, b in pairs), "wrong with greedy": sum(not a for a, _ in pairs), "words": total})
    return pd.DataFrame(rows)


def judges(clips, out):
    """How good is each language model by itself? (1) Bits per letter for the correct text: lower means better prediction.
    (2) When greedy is wrong, does the model find the correct sentence more likely than the wrong one?"""
    from gpt import GPT, as_written

    gpt = GPT()
    char, word = TextModel(folder_of("char")), TextModel(folder_of("word"))
    models = {"letter n-gram": lambda x: [char.text(t) for t in x], "word n-gram": lambda x: [word.text(t) for t in x],
              "GPT, small letters": lambda x: gpt.score(list(x)), "GPT, capital at the start": lambda x: gpt.score([as_written(t) for t in x])}
    truth, greedy = clips.truth.map(middle), pd.Series([match_middle(t, h)[2] for t, h in zip(clips.truth, out.greedy)])
    wrong, letters, rows = (truth != greedy).to_numpy(), truth.str.len().to_numpy(), []
    for name, score in models.items():
        right, heard = np.array(score(truth)), np.array(score(greedy))
        row = {"model": name, "bits per letter": -right.sum() / np.log(2) / letters.sum()}
        for source in sorted(set(clips.source)):
            row[f"bits per letter, {source}"] = -right[clips.source == source].sum() / np.log(2) / letters[clips.source == source].sum()
        rows.append(row | {"prefers the correct sentence %": (right > heard)[wrong].mean() * 100})
    return pd.DataFrame(rows)


def rare_words(clips, out):
    """Error rate of words by how often they are in the text that the n-grams learned from."""
    folder = folder_of("word")
    count = dict(zip((folder / "words.txt").read_text(encoding="utf-8").split("\n"), map(int, (folder / "counts.txt").read_text().split())))
    group = lambda w: (c := count.get(w, 0)) and ("3 to 100 times" if c <= 100 else "101 to 10,000 times" if c <= 10_000 else "more than 10,000 times") or "never, or 1 to 2 times"
    rows = {}
    for m in NAMES:
        pairs = pd.DataFrame([(group(a), a != b) for t, h in zip(clips.truth, out[m]) for a, b in word_pairs(t, h)], columns=["group", "wrong"])
        rows[NAMES[m]] = pairs.groupby("group").wrong.mean() * 100
        size = pairs.group.value_counts()
    return pd.DataFrame(rows).T.rename_axis("method").reset_index(), size


def kind_of_error(truth, heard):
    """What went wrong in one word?"""
    if heard is None:
        return "word missing, split or joined"
    ops = Levenshtein.editops(truth, heard)
    if len(ops) > 2:
        return "very different word"
    changed = {truth[o.src_pos] for o in ops if o.tag != "insert"} | {heard[o.dest_pos] for o in ops if o.tag != "delete"}
    place = "ending" if min(o.src_pos for o in ops) >= len(truth) / 2 else "beginning"
    return f"{'vowel' if changed <= VOWELS else 'consonant'} in the {place}"


def error_kinds(clips, out, best):
    table = {}
    for m in ("greedy", "beam", best, "gpt"):
        table[NAMES[m]] = pd.Series([kind_of_error(a, b) for t, h in zip(clips.truth, out[m]) for a, b in word_pairs(t, h) if a != b]).value_counts()
    return pd.DataFrame(table).fillna(0).astype(int).rename_axis("kind").reset_index()


def candidate_lists(clips):
    """How many errors would a perfect judge leave, if it could choose from the first N candidates?"""
    table, rows = pd.read_parquet(DATA / "candidates_gpt.parquet"), []
    table = table[table.clip_id.isin(clips.clip_id)]
    words = count_totals(clips.truth)[1].sum()
    for system, part in table.groupby("system"):
        c = Candidates(part, clips)
        errors = np.where(np.isinf(c.sound), 1e6, c.word_errors)
        rows += [{"system": system, "candidates": n, "WER of a perfect judge": errors[:, :n].min(1).sum() / words * 100} for n in (1, 2, 5, 10, 20, 50)]
    return pd.DataFrame(rows).pivot(index="candidates", columns="system", values="WER of a perfect judge").reset_index()


def examples(clips, out, best, count=8):
    rng, lines = np.random.default_rng(5), []
    errors = {m: count_errors(clips.truth, out[m])[1] for m in ("greedy", best, "gpt")}
    groups = {f"{NAMES[best]} fixes a mistake": errors[best] < errors["greedy"], f"{NAMES[best]} makes it worse": errors[best] > errors["greedy"],
              "The GPT improves the n-gram": errors["gpt"] < errors[best], "The GPT makes the n-gram worse": errors["gpt"] > errors[best]}
    for title, chosen in groups.items():
        rows = np.flatnonzero(chosen)
        lines.append(f"\n## {title} ({len(rows)} clips, {min(count, len(rows))} random examples)")
        for i in rng.choice(rows, min(count, len(rows)), replace=False):
            lines += [f"  correct: {clips.truth[i]}", f"  greedy:  {out.greedy[i]}", f"  n-gram:  {out[best][i]}", f"  + GPT:   {out.gpt[i]}", ""]
    return "\n".join(lines)


def why():
    best = json.loads((RESULTS / "rescoring_weights.json").read_text())["best n-gram"]
    clips, out = load()
    rare, sizes = rare_words(clips, out)
    print("words per group:", sizes.to_dict())
    for name, table in {"fixed_and_broken": fixed_and_broken(clips, out, best), "judges": judges(clips, out), "rare_words": rare, "error_kinds": error_kinds(clips, out, best), "candidates": candidate_lists(clips)}.items():
        table = table.round(2)
        table.to_csv(RESULTS / f"why_{name}.csv", index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")
    (RESULTS / "examples.txt").write_text(examples(clips, out, best), encoding="utf-8")


def timing():
    """Why does the word n-gram lose, although it predicts text better? Is it because it speaks too late?

    (1) Give both n-grams only the finished candidates of a search without language model, like the GPT.
    (2) Give the word n-gram a wider search, so that fewer correct words are thrown away before they are complete."""
    clips, weights = read_clips(), json.loads(search.WEIGHT_FILE.read_text())
    table = pd.read_parquet(DATA / "candidates_gpt.parquet")
    table = table[table.system == "none"].copy()
    models = {kind: TextModel(folder_of(kind)) for kind in ("char", "word")}
    complete = [t.rpartition(" ")[0] for t in table.text]
    points = {kind: np.array([m.text(t + " " * (kind == "char" and t != "")) for t in complete]) for kind, m in models.items()}
    test, (_, words) = (clips.split == "test").to_numpy(), count_totals(clips.truth)
    rows = []
    for name, use in (("letter n-gram", ("char",)), ("word n-gram", ("word",)), ("both n-grams", ("char", "word"))):
        system = "both" if len(use) == 2 else use[0]
        table["gpt"] = sum(weights[system][kind] * points[kind] for kind in use)
        late = Candidates(table, clips)
        errors = late.pick(late.word_errors, late.choose(**late.tune("gpt", use_ngram=False)))[test].sum()
        inside = pd.read_csv(DATA / "outputs.csv", keep_default_na=False)[system]
        rows.append({"language model": name, "only after the search, WER": errors / words[test].sum() * 100, "inside the search, WER": count_errors(clips.truth[test], inside[test])[1].sum() / words[test].sum() * 100})
    after = pd.DataFrame(rows).round(2)
    after.to_csv(RESULTS / "why_timing.csv", index=False)
    print(after.to_string(index=False), flush=True)

    clips, rows = read_clips("test").sample(500, random_state=0).reset_index(drop=True), []
    probabilities = read_probabilities(clips.clip_id)
    with Pool(search.PROCESSES, search.load_models, ({"char": 1.0, "word": 1.0},)) as pool:
        for width in (10, 50, 250):
            row = {"beam width": width}
            for system in ("char", "word"):
                texts = [r[0][0] for r in pool.map(search.decode_one, [(system, search.Weights(**weights[system]), p, width, 1) for p in probabilities], chunksize=5)]
                row[f"{system} n-gram, WER"] = search.error_rates(clips.truth, texts)[1]
            rows.append(row)
    width = pd.DataFrame(rows).round(2)
    width.to_csv(RESULTS / "why_beam_width.csv", index=False)
    print(width.to_string(index=False))


def text_size():
    """Does the n-gram need more text? Every size gets its own best weights on the same dev clips."""
    clips = read_clips("dev").sample(search.TUNE_CLIPS, random_state=0).reset_index(drop=True)
    probabilities, rows = read_probabilities(clips.clip_id), []
    for share in SHARES:
        with Pool(search.PROCESSES, search.load_models, ({"char": share, "word": share},)) as pool:
            for system in ("char", "word"):
                settings = search.grid(system)
                texts = [r[0][0] for r in pool.map(search.decode_one, [(system, w, p, 25, 1) for w in settings for p in probabilities], chunksize=20)]
                rates = [search.error_rates(clips.truth, texts[i * len(clips) : (i + 1) * len(clips)]) for i in range(len(settings))]
                (cer, wer), w = min(zip(rates, settings), key=lambda r: r[0][1])
                rows.append({"model": system, "share of the text": share, "WER": wer, "CER": cer, "weights": astuple(w)})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).round(2).to_csv(RESULTS / "why_text_size.csv", index=False)


if __name__ == "__main__":
    {"why": why, "timing": timing, "text_size": text_size}[sys.argv[1]]()
