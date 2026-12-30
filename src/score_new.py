"""Day 2: test the unchanged system on the new recordings. Every word counts, because these sentences are complete.

Run:  .venv/Scripts/python src/score_new.py
First listen to all clips on the page /check of src/record.py. No weight is chosen here: all of them come from the old dev part.
The split is decided once, by reader, before any result is seen, and saved in results/new_split.json: about 30% dev (for the
choices of days 3 and 4) and the rest test. With fewer than FEWEST_DEV readers all of them are test, because a dev part of one
person says little and would cost a test voice; then days 3 and 4 choose on the old dev clips. Only the test part is shown, and only results without voices are written to results/.
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
from rapidfuzz.distance import Levenshtein

import search
from beam import Weights, greedy
from common import DATA, RESULTS, ROOT, SAMPLE_RATE
from methods import NAMES
from text_errors import bootstrap_rate, interval, pick_groups

FEWEST, FEWEST_DEV, FULL = 3, 6, 40  # readers to score at all, readers to have a dev part, and clips of one reader
METHODS = ("greedy", "both", "gpt")


def read_new(folder):
    """The checked clips of every reader who finished, and what is still missing."""
    parts, missing = [], []
    for place in sorted(folder.glob("reader_*")):
        reader = int(place.name[-2:])
        if reader == 0 or not (place / "clips.csv").exists():
            continue
        clips = pd.read_csv(place / "clips.csv", keep_default_na=False)
        checks = pd.read_csv(place / "checks.csv", keep_default_na=False) if (place / "checks.csv").exists() else pd.DataFrame(columns=["file", "use", "truth", "names"])
        unchecked = (~clips.file.isin(checks.file)).sum()
        if len(clips) < FULL or unchecked:
            missing.append(f"reader {reader}: {len(clips)} of {FULL} clips recorded, {unchecked} of them not listened to")
            continue
        clips = clips.drop(columns=["truth", "names", "marked"]).merge(checks[["file", "use", "truth", "names", "changed"]], on="file")
        parts.append(clips.assign(path=[str(place / f) for f in clips.file]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), missing


def split_readers(readers, file):
    """Choose the dev readers by lot, once. Later runs read the saved choice, so nobody can change it after seeing results."""
    readers = sorted(int(r) for r in readers)
    if not file.exists():
        order = np.random.default_rng(42).permutation(readers).tolist()
        dev = round(0.3 * len(readers)) if len(readers) >= FEWEST_DEV else 0
        file.write_text(json.dumps({"dev": sorted(order[:dev]), "test": sorted(order[dev:])}))
    split = json.loads(file.read_text())
    if sorted(split["dev"] + split["test"]) != readers:
        raise SystemExit(f"The split was made for readers {sorted(split['dev'] + split['test'])}, but now there are {readers}. Do not add or remove readers after the first scoring.\nIf a reader asked for deletion, take the number out of {file}.")
    return split


def muted_share(paths):
    """Share of samples that are exactly zero. A real room is never silent, so many zeros mean that software muted the pauses."""
    return float(np.mean([(sf.read(p, dtype="int16", always_2d=True)[0] == 0).mean() for p in paths]))


def whole_errors(truth, heard):
    """Wrong and all characters, wrong and all words, of complete sentences."""
    pairs = list(zip(truth, heard))
    return {"CER": (np.array([Levenshtein.distance(t, h) for t, h in pairs]), np.array([len(t) for t, _ in pairs])),
            "WER": (np.array([Levenshtein.distance(t.split(), h.split()) for t, h in pairs]), np.array([len(t.split()) for t, _ in pairs]))}


def recognise(clips, data):
    """The answers of the three unchanged methods. Probabilities and candidates are kept for days 3 and 4."""
    # Loaded here, not at the top: the search processes also load this file, and 8 copies of PyTorch need too much memory.
    import torch
    import torchaudio

    from acoustic import Listener
    from gpt import GPT, as_written, without_last_word

    listen, probabilities = Listener(), {}
    for clip, path in zip(clips.file, clips.path):
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = torchaudio.functional.resample(torch.from_numpy(audio.mean(1)), rate, SAMPLE_RATE).numpy()
        probabilities[clip] = listen(audio)[0]
    del listen
    torch.cuda.empty_cache()
    np.savez(data / "new_probabilities.npz", **probabilities)
    probabilities = [probabilities[c].astype(np.float32) for c in clips.file]
    weights = Weights(**json.loads(search.WEIGHT_FILE.read_text())["both"])
    with Pool(search.PROCESSES, search.load_models, ({"char": 1.0, "word": 1.0},)) as pool:
        found = pool.map(search.decode_one, [("both", weights, p, search.WIDTH, search.KEEP) for p in probabilities], chunksize=5)
    table = pd.DataFrame([(c, *r) for c, results in zip(clips.file, found) for r in results], columns=["file", "text", "sound", "total"])
    table["gpt"] = GPT().score([as_written(without_last_word(t)) for t in table.text])
    table.to_parquet(data / "new_candidates.parquet", index=False)
    w = json.loads((RESULTS / "rescoring_weights.json").read_text())["gpt"]
    table["final"] = table.sound + w["ngram"] * (table.total - table.sound) + w["gpt"] * table.gpt + w["length"] * (table.text.str.count(" ") + (table.text != ""))
    best = table.loc[table.groupby("file").final.idxmax()].set_index("file").text
    return clips.assign(greedy=[greedy(p) for p in probabilities], both=[r[0][0] for r in found], gpt=clips.file.map(best))


def tables(out, methods=METHODS, pairs=(("both", "greedy"), ("gpt", "both")), names=NAMES):
    """Error rates with 95% ranges. Readers are drawn again, not clips: clips of one reader are alike."""
    errors, rows, changes = {m: whole_errors(out.truth, out[m]) for m in methods}, [], []
    groups = {"all": np.ones(len(out), bool)} | {p: (out.part == p).to_numpy() for p in ("quiet", "noisy")} | {k: (out.kind == k).to_numpy() for k in ("everyday", "news", "names")}
    for group, keep in groups.items():
        draws = pick_groups(out.reader[keep])
        redraw = lambda m: bootstrap_rate(errors[m]["WER"][0][keep], errors[m]["WER"][1][keep], draws) * 100
        rate = lambda m, kind: errors[m][kind][0][keep].sum() / errors[m][kind][1][keep].sum() * 100
        for m in methods:
            low, high = interval(redraw(m))
            rows.append({"clips": group, "method": names[m], "WER": rate(m, "WER"), "WER low": low, "WER high": high, "CER": rate(m, "CER"),
                         "sentences without error": (errors[m]["WER"][0][keep] == 0).mean() * 100, "words": errors[m]["WER"][1][keep].sum()})
        for m, base in pairs:
            low, high = interval(redraw(m) - redraw(base))
            changes.append({"clips": group, "method": names[m], "compared with": names[base], "WER change": rate(m, "WER") - rate(base, "WER"), "low": low, "high": high})
    return pd.DataFrame(rows).round(2), pd.DataFrame(changes).round(2)


def main(folder=ROOT / "recordings", results=RESULTS, data=DATA):
    clips, missing = read_new(folder)
    print(*missing, sep="\n")
    readers = clips.reader.nunique() if len(clips) else 0
    if missing or readers < FEWEST:
        raise SystemExit(f"{readers} readers are ready; at least {FEWEST} are needed, and every reader in the folder must be finished. Nothing was scored.")
    split = split_readers(clips.reader.unique(), results / "new_split.json")
    used = clips[clips.use == "yes"].reset_index(drop=True)
    print(f"{len(clips)} clips from {readers} readers. Not usable: {(clips.use == 'no').sum()}. Text corrected: {(used.changed == 'yes').sum()}.")
    print(f"Exactly silent: {muted_share(used.path):.0%} of the sound. Clips with short gaps: {(used.holes.astype(int) > 0).sum()}.")
    print("Microphones (clips):", used.microphone.value_counts().to_dict())
    used["split"] = np.where(used.reader.isin(split["dev"]), "dev", "test")
    out = recognise(used, data)
    out.drop(columns="path").to_csv(data / "new_outputs.csv", index=False)
    rates, changes = tables(out[out.split == "test"].reset_index(drop=True))
    rates.to_csv(results / "new_results.csv", index=False)
    changes.to_csv(results / "new_comparisons.csv", index=False)
    print(f"Test: readers {split['test']}. Dev, not shown: readers {split['dev']}.", rates.to_string(index=False), changes.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
