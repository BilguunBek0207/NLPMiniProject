"""Day 4: the LSTM inside the beam search, compared with the letter n-gram. Only the old dev clips are used.

Run:  .venv/Scripts/python src/neural_search.py      after src/neural.py train. Writes results/neural_*.csv (about 25 minutes)
The weights are chosen as in src/search.py: a grid on 300 dev clips with 25 beginnings. Then all dev clips are searched with
50 beginnings, like the n-gram systems, and the time per clip is measured with one process alone.
"""
import json
import time
from dataclasses import asdict
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

import search
from beam import Beam, Weights
from common import DATA, RESULTS, read_clips, read_probabilities
from name_list import read_names
from ngram import TextModel, folder_of
from text_errors import bootstrap_rate, count_errors, count_totals, interval, pick_groups

SYSTEMS = {"char": ("char",), "both": ("char", "word"), "neural": ("neural",), "char_neural": ("char", "neural"), "neural_word": ("neural", "word")}
NAMES = {"char": "Letter n-gram", "both": "Both n-grams (best now)", "neural": "LSTM", "char_neural": "Letter n-gram + LSTM", "neural_word": "LSTM + word n-gram"}
# The first grid, then a few weights past its edge, because the best weights of the first grid were all on its edge.
GRIDS = {"neural": [Weights(neural=n, length=b) for n, b in [*product((0.3, 0.5, 0.7, 0.9, 1.1), (0, 1.5, 3)), *product((1.3, 1.5), (1.5, 3))]],
         "char_neural": [Weights(char=c, neural=n, length=b) for c, n, b in dict.fromkeys([*product((0.2, 0.4), (0.3, 0.5, 0.7), (0, 1.5, 3)), *product((0.4, 0.6), (0.7, 0.9), (1.5, 3))])],
         "neural_word": [Weights(neural=n, word=w, length=b) for n, w, b in dict.fromkeys([*product((0.45, 0.6, 0.8), (0.2, 0.35, 0.5), (1, 2, 3.5)), *product((0.8, 1.0), (0.5, 0.65), (3.5, 5))])]}
PROCESSES, TIME_CLIPS = 4, 100  # every process has its own LSTM on the graphics card
WEIGHT_FILE = RESULTS / "neural_weights.json"
models = {}


def load_models():
    from neural import Scorer  # here, so that only the search processes load PyTorch

    models.update(char=TextModel(folder_of("char")), word=TextModel(folder_of("word")), neural=Scorer())


def decode_one(job):
    system, weights, probabilities, width, keep = job
    for model in (models["char"], models["word"]):
        if len(model.cache) > 500_000:
            model.cache.clear()
    start = time.perf_counter()
    names = read_names() if weights.name else frozenset()
    found = Beam(weights, **{kind: models[kind] for kind in SYSTEMS[system]}, width=width, names=names)(probabilities)[:keep]
    return found, time.perf_counter() - start


def rate(truth, texts):
    return search.error_rates(truth, texts)


def tune(pool):
    """Weights that were already tried (results/neural_tuning.csv) are not searched again."""
    clips = read_clips("dev").sample(search.TUNE_CLIPS, random_state=0).reset_index(drop=True)
    probabilities, file = read_probabilities(clips.clip_id), RESULTS / "neural_tuning.csv"
    rows = pd.read_csv(file).to_dict("records") if file.exists() else []
    tried = {(r["system"], Weights(**{k: r[k] for k in asdict(Weights())})) for r in rows}
    for system, settings in GRIDS.items():
        settings = [w for w in settings if (system, w) not in tried]
        texts = [r[0][0][0] for r in pool.map(decode_one, [(system, w, p, 25, 1) for w in settings for p in probabilities], chunksize=10)]
        for i, w in enumerate(settings):
            cer, wer = rate(clips.truth, texts[i * len(clips) : (i + 1) * len(clips)])
            rows.append({"system": system, **asdict(w), "CER": cer, "WER": wer})
        print(f"{system}: tuned", flush=True)
    rows = pd.DataFrame(rows)
    rows.round(3).to_csv(file, index=False)
    best = rows.loc[rows.groupby("system", sort=False).WER.idxmin()]
    WEIGHT_FILE.write_text(json.dumps({r.system: {k: getattr(r, k) for k in ("char", "word", "length", "neural")} for r in best.itertuples()}, indent=2))
    print(best.round(2).to_string(index=False), flush=True)


def weights_of():
    old = json.loads(search.WEIGHT_FILE.read_text())
    return {s: Weights(**w) for s, w in ({"char": old["char"], "both": old["both"]} | json.loads(WEIGHT_FILE.read_text())).items()}


def decode_dev(pool, clips, probabilities):
    """Best 50 sentences of every dev clip. The n-gram systems were already searched in the same way by src/search.py.
    A system is searched again only if its weights changed."""
    weights, parts, file = weights_of(), [], DATA / "neural_candidates.parquet"
    old = pd.read_parquet(DATA / "candidates.parquet")
    old = old[old.clip_id.isin(clips.clip_id) & old.system.isin(["char", "both"])]
    done = pd.read_parquet(file) if file.exists() else pd.DataFrame(columns=["system", "weights"])
    for system in ("neural", "char_neural", "neural_word"):
        same = done[(done.system == system) & (done.weights == json.dumps(asdict(weights[system])))]
        if len(same):
            old = pd.concat([old, same.drop(columns="weights")])
            continue
        found = pool.map(decode_one, [(system, weights[system], p, search.WIDTH, search.KEEP) for p in probabilities], chunksize=5)
        parts += [(system, clip, rank, *r, json.dumps(asdict(weights[system]))) for clip, (result, _) in zip(clips.clip_id, found) for rank, r in enumerate(result)]
        print(f"{system}: all dev clips searched", flush=True)
    new = pd.DataFrame(parts, columns=["system", "clip_id", "rank", "text", "sound", "total", "weights"])
    table = pd.concat([old, new], ignore_index=True)
    table.assign(weights=table.system.map(lambda s: json.dumps(asdict(weights[s])))).to_parquet(file, index=False)
    return table


def timing(clips, probabilities):
    """Seconds per clip with 50 beginnings, one process alone, on the same 100 dev clips for every system."""
    weights, rows = weights_of(), []
    load_models()
    sample = np.random.default_rng(0).choice(len(clips), TIME_CLIPS, replace=False)
    seconds = clips.seconds.to_numpy()[sample].mean()
    for system in SYSTEMS:
        decode_one((system, weights[system], probabilities[sample[0]], search.WIDTH, 1))  # warm up
        spent = [decode_one((system, weights[system], probabilities[i], search.WIDTH, 1))[1] for i in sample]
        rows.append({"system": system, "seconds per clip": np.mean(spent), "seconds of sound per clip": seconds})
    return pd.DataFrame(rows)


def compare(clips, table, times):
    best = table[table["rank"] == 0].set_index(["system", "clip_id"]).text
    words = count_totals(clips.truth)[1]
    draws = pick_groups(clips.talk)
    errors = {s: count_errors(clips.truth, best[s].loc[clips.clip_id].to_numpy()) for s in SYSTEMS}
    redraw = lambda s: bootstrap_rate(errors[s][1], words, draws) * 100
    rows = []
    for s in SYSTEMS:
        cer, wer = rate(clips.truth, best[s].loc[clips.clip_id])
        row = {"system": NAMES[s], "dev WER": wer, "dev CER": cer, "seconds per clip": times.set_index("system").loc[s, "seconds per clip"]}
        for base in ("char", "both"):
            low, high = interval(redraw(s) - redraw(base))
            row |= {f"change vs {base}": (errors[s][1].sum() - errors[base][1].sum()) / words.sum() * 100, f"low vs {base}": low, f"high vs {base}": high}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    start, clips = time.perf_counter(), read_clips("dev")
    probabilities = read_probabilities(clips.clip_id)
    with Pool(PROCESSES, load_models) as pool:
        tune(pool)
        table = decode_dev(pool, clips, probabilities)
    times = timing(clips, probabilities)
    result = compare(clips, table, times).round(3)
    result.to_csv(RESULTS / "neural_dev.csv", index=False)
    print(result.T.to_string(), f"{time.perf_counter() - start:.0f} s", sep="\n\n")


if __name__ == "__main__":
    main()
