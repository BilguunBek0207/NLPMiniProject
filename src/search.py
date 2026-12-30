"""Step 2: turn letter probabilities into sentences, with and without n-gram language models.

Run:  .venv/Scripts/python src/search.py tune         choose alpha and beta on dev -> results/search_weights.json
      .venv/Scripts/python src/search.py decode       best 50 sentences of every clip -> data/candidates.parquet
"""
import json
import sys
import time
from dataclasses import asdict
from itertools import product
from multiprocessing import Pool

import pandas as pd

from beam import Beam, Weights
from common import DATA, RESULTS, read_clips, read_probabilities
from name_list import read_names
from ngram import TextModel, folder_of
from text_errors import count_errors, count_totals

SYSTEMS = {"none": (), "char": ("char",), "word": ("word",), "both": ("char", "word")}
WIDTH, KEEP, PROCESSES, TUNE_CLIPS = 50, 50, 8, 300
WEIGHT_FILE = RESULTS / "search_weights.json"
models = {}


def load_models(shares):
    models.update({kind: TextModel(folder_of(kind, share)) for kind, share in shares.items()})


def decode_one(job):
    system, weights, probabilities, width, keep = job
    for model in models.values():
        if len(model.cache) > 500_000:  # keep memory use small
            model.cache.clear()
    return Beam(weights, **{kind: models[kind] for kind in SYSTEMS[system]}, width=width, names=read_names() if weights.name else frozenset())(probabilities)[:keep]


def error_rates(truth, heard):
    chars, words = count_errors(truth, heard)
    return tuple(e.sum() / t.sum() * 100 for e, t in zip((chars, words), count_totals(truth)))


def grid(system):
    """Combinations to try. alpha = 0 is not here: that is the system "none"."""
    char, word, beta = {"char": ((0.3, 0.5, 0.7, 0.9, 1.1), (0,), (0, 1.5, 3)), "word": ((0,), (0.15, 0.3, 0.45, 0.6, 0.8), (1.5, 4.5, 6, 8)),
                        "both": ((0.45, 0.6, 0.8), (0.2, 0.35, 0.5), (1, 2, 3.5))}[system]
    return [Weights(*w) for w in product(char, word, beta)]


def tune(pool):
    clips = read_clips("dev").sample(TUNE_CLIPS, random_state=0).reset_index(drop=True)
    probabilities, rows = read_probabilities(clips.clip_id), []
    for system in ("char", "word", "both"):
        settings = grid(system)
        jobs = [(system, w, p, 25, 1) for w in settings for p in probabilities]
        texts = [r[0][0] for r in pool.map(decode_one, jobs, chunksize=20)]
        for i, w in enumerate(settings):
            cer, wer = error_rates(clips.truth, texts[i * len(clips) : (i + 1) * len(clips)])
            rows.append({"system": system, **asdict(w), "CER": cer, "WER": wer})
    rows = pd.DataFrame(rows)
    rows.round(3).to_csv(RESULTS / "search_tuning.csv", index=False)
    best = rows.loc[rows.groupby("system", sort=False).WER.idxmin()]
    WEIGHT_FILE.write_text(json.dumps({r.system: {"char": r.char, "word": r.word, "length": r.length} for r in best.itertuples()} | {"none": asdict(Weights())}, indent=2))
    print(best.round(2).to_string(index=False))


def decode(pool):
    weights = {s: Weights(**w) for s, w in json.loads(WEIGHT_FILE.read_text()).items()}
    clips, parts = read_clips(), []
    probabilities = read_probabilities(clips.clip_id)
    for system in SYSTEMS:
        start = time.perf_counter()
        results = pool.map(decode_one, [(system, weights[system], p, WIDTH, KEEP) for p in probabilities], chunksize=20)
        print(f"{system}: {time.perf_counter() - start:.0f} s for {len(clips)} clips", flush=True)
        parts += [(system, clip, rank, *r) for clip, result in zip(clips.clip_id, results) for rank, r in enumerate(result)]
    pd.DataFrame(parts, columns=["system", "clip_id", "rank", "text", "sound", "total"]).to_parquet(DATA / "candidates.parquet", index=False)


if __name__ == "__main__":
    start = time.perf_counter()
    with Pool(PROCESSES, load_models, ({"char": 1.0, "word": 1.0},)) as pool:
        {"tune": tune, "decode": decode}[sys.argv[1]](pool)
    print(f"{time.perf_counter() - start:.0f} s")
