"""Day 3: two ideas against wrong names. (1) A bonus in the search for words in a list of names. (2) Careful mode: keep the
word that MMS heard if MMS was very sure of it.

Run:  .venv/Scripts/python src/protect.py      Writes results/protect_*.csv and results/new_names.csv
Everything is chosen and compared on the old dev clips. The new recordings are only used to count how often the unchanged
system of day 2 gets names wrong. Nothing here is tried on them; that happens once, on day 5.
"""
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

import search
from beam import Weights
from common import DATA, RESULTS, read_clips, read_probabilities
from name_list import read_names
from ngram import LETTERS
from text_errors import bootstrap_rate, count_errors, count_totals, interval, match_words, pick_groups, word_pairs

BONUSES = (0, 1, 2, 4, 6, 8, 10, 13, 16)
LIMITS = (0.5, 0.7, 0.9, 0.99, 0.999, None)  # None: never keep the word of MMS


def heard_words(probabilities):
    """The greedy words, each with how sure MMS was: the probability of its least certain letter."""
    best, words, last = probabilities.argmax(1), [["", 1.0]], 0
    for i, b in enumerate(best):
        if b and LETTERS[b - 1] == " ":
            words.append(["", 1.0])
        elif b:
            if b != last:  # a new letter starts here and lasts as long as the same letter goes on
                end = i + int(np.argmin(np.r_[best[i:] == b, False]))
                words[-1][0] += LETTERS[b - 1]
                words[-1][1] = min(words[-1][1], float(np.exp(probabilities[i:end, b].max())))
        last = b
    return [(w, p) for w, p in words if w]


def careful(text, heard, limit):
    """Put back the words of MMS that were at least `limit` sure. Only where one word was replaced by one other word."""
    if limit is None:
        return text
    words = text.split()
    for i, j in replaced([w for w, _ in heard], words):
        if heard[i][1] >= limit:
            words[j] = heard[i][0]
    return " ".join(words)


def replaced(old, new):
    """Positions (old, new) of the words that were replaced one by one."""
    return [pair for op in Levenshtein.opcodes(old, new) if op.tag == "replace" for pair in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end))]


def search_with_names(clips, probabilities):
    """The final sentences (search, then GPT with the old weights) for every size of the bonus."""
    base = Weights(**json.loads(search.WEIGHT_FILE.read_text())["both"])
    settings = [Weights(base.char, base.word, base.length, b) for b in BONUSES]
    with Pool(search.PROCESSES, search.load_models, ({"char": 1.0, "word": 1.0},)) as pool:
        found = pool.map(search.decode_one, [("both", w, p, search.WIDTH, search.KEEP) for w in settings for p in probabilities], chunksize=20)
    table = pd.DataFrame([(BONUSES[i // len(clips)], i % len(clips), *r) for i, results in enumerate(found) for r in results], columns=["bonus", "clip", "text", "sound", "total"])
    old = pd.read_parquet(DATA / "candidates_gpt.parquet", columns=["text", "gpt"]).drop_duplicates("text").set_index("text").gpt
    new = table.text[~table.text.isin(old.index)].drop_duplicates()
    if len(new):
        from gpt import GPT, as_written, without_last_word  # here, because the search processes must not load PyTorch

        old = pd.concat([old, pd.Series(GPT().score([as_written(without_last_word(t)) for t in new]), index=new)])
    print(f"{len(new)} new candidates scored by the GPT", flush=True)
    w, names = json.loads((RESULTS / "rescoring_weights.json").read_text())["gpt"], read_names()
    unique = table.text.drop_duplicates()
    count = table.text.map(dict(zip(unique, (sum(x in names for x in t.split()[:-1]) for t in unique))))  # the last word may be cut off: no bonus, as in the search
    points = table.bonus * count
    table["final"] = table.sound + w["ngram"] * (table.total - table.sound - points) + points + w["gpt"] * table.text.map(old) + w["length"] * (table.text.str.count(" ") + (table.text != ""))
    best = table.loc[table.groupby(["bonus", "clip"]).final.idxmax()]
    return {b: rows.sort_values("clip").text.tolist() for b, rows in best.groupby("bonus")}


def name_errors(pairs, base, names):
    """Wrong, fixed and broken words, for names and for other words. pairs and base: (correct word, heard word) for every correct word."""
    row = {}
    for group, inside in (("names", True), ("other", False)):
        ok = [(b[0] == b[1], p[0] == p[1]) for b, p, n in zip(base, pairs, names) if n == inside]
        row |= {f"{group}: words": len(ok), f"{group}: % wrong": 100 * np.mean([not p for _, p in ok]), f"{group}: fixed": sum(p and not b for b, p in ok), f"{group}: broken": sum(b and not p for b, p in ok)}
    return row


def compare(clips, texts, heard):
    """Every bonus and limit on dev. `best now` is the system without both ideas."""
    words, listed = count_totals(clips.truth)[1], read_names()
    draws, all_texts = pick_groups(clips.talk), {(b, l): [careful(t, h, l) for t, h in zip(texts[b], heard)] for b in BONUSES for l in LIMITS}
    errors = {k: count_errors(clips.truth, t) for k, t in all_texts.items()}
    pairs = {k: [p for t, h in zip(clips.truth, all_texts[k]) for p in word_pairs(t, h)] for k in all_texts}
    now, rows = (0, None), []
    names = [t in listed for t, _ in pairs[now]]
    for (b, l), (chars, wrong) in errors.items():
        low, high = interval(bootstrap_rate(wrong, words, draws) * 100 - bootstrap_rate(errors[now][1], words, draws) * 100)
        rows.append({"bonus": b, "limit": l, "WER": wrong.sum() / words.sum() * 100, "WER change": (wrong.sum() - errors[now][1].sum()) / words.sum() * 100, "low": low, "high": high,
                     "wrong letters": int(chars.sum())} | name_errors(pairs[b, l], pairs[now], names))
    return pd.DataFrame(rows)


def best_settings(table):
    """The lowest WER (then the fewest wrong letters) for each idea alone and for both. Switching an idea off is also allowed."""
    pick = lambda rows: rows.sort_values(["WER", "wrong letters"], kind="stable").iloc[0]
    off, no_limit = table.bonus == 0, table.limit.isna()
    chosen = {"best now": table[off & no_limit].iloc[0], "name list": pick(table[~off & no_limit]), "careful mode": pick(table[off & ~no_limit]), "both ideas": pick(table[~off & ~no_limit])}
    return pd.DataFrame([{"system": k} | v.to_dict() for k, v in chosen.items()])


def sure_words(clips, texts, heard):
    """Why careful mode fails: where the system replaced a word that MMS was sure of, who was right?"""
    rows = []
    for limit in (0.9, 0.95, 0.99, 0.999):
        right = []
        for truth, text, words in zip(clips.truth, texts, heard):
            truth, text = truth.split(), text.split()
            right += [(text[j] in truth, words[i][0] in truth) for i, j in replaced([w for w, _ in words], text) if words[i][1] >= limit]
        rows.append({"MMS at least this sure": limit, "words replaced": len(right), "% new word right": 100 * np.mean([a for a, _ in right]), "% word of MMS right": 100 * np.mean([b for _, b in right])})
    return pd.DataFrame(rows)


def new_names():
    """Names in the new recordings, marked by hand, with the unchanged system of day 2."""
    out, listed, rows = pd.read_csv(DATA / "new_outputs.csv", keep_default_na=False), read_names(), []
    marked = [w in set(n.replace("|", " ").split()) for t, n in zip(out.truth, out.names) for w in t.split()]
    base = None
    for method in ("greedy", "both", "gpt"):
        pairs = [p for t, h in zip(out.truth, out[method]) for p in match_words(t.split(), h.split())]
        base = base or pairs
        rows.append({"method": method} | name_errors(pairs, base, marked))
    words = [w for t in out.truth for w in t.split()]
    print(f"in the list: {np.mean([w in listed for w, m in zip(words, marked) if m]):.0%} of the {sum(marked)} names, {np.mean([w in listed for w, m in zip(words, marked) if not m]):.1%} of the other words")
    return pd.DataFrame(rows)


def main():
    start, clips = time.perf_counter(), read_clips("dev")
    probabilities = read_probabilities(clips.clip_id)
    texts = search_with_names(clips, probabilities)
    old = pd.read_csv(DATA / "outputs.csv", keep_default_na=False).set_index("clip_id").gpt[clips.clip_id].tolist()
    assert texts[0] == old, "without a bonus, the result must be the same as before"
    heard = [heard_words(p) for p in probabilities]
    table, sure = compare(clips, texts, heard), sure_words(clips, texts[0], heard)
    chosen, names = best_settings(table), new_names()
    for name, rows in (("grid", table), ("dev", chosen), ("sure_words", sure)):
        rows.round(3).to_csv(RESULTS / f"protect_{name}.csv", index=False)
    names.round(2).to_csv(RESULTS / "new_names.csv", index=False)
    show = table[(table.bonus == 0) | table.limit.isna()]
    print(show.round(2).T.to_string(), chosen.round(2).T.to_string(), sure.round(1).to_string(index=False), names.round(1).to_string(index=False), f"{time.perf_counter() - start:.0f} s", sep="\n\n")


if __name__ == "__main__":
    main()
