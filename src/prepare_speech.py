"""Turn the downloaded speech into 16 kHz audio, and divide it into dev (for choices) and test (for results).

Run:  .venv/Scripts/python src/prepare_speech.py
One recording session (a church conference or a day in parliament) is never in both parts. So most speakers and all topics of the test set are new.
"""
import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio

from common import DATA, SAMPLE_RATE
from text_errors import clean

DEV_SHARE = 0.3
SOURCES = {"lds_general_conference": "church", "parliament_mn": "parliament"}
COLUMNS = ["clip_id", "segment_id", "source", "session_date", "source_start_s", "source_end_s", "text", "cer"]


def main():
    audio, parts = {}, []
    for path in sorted((DATA / "worldspeech_mn/data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(200, columns=["audio", *COLUMNS]):
            rows = batch.to_pandas()
            for clip, sound in zip(rows.clip_id, rows.audio):
                wave, rate = sf.read(io.BytesIO(sound["bytes"]), dtype="float32", always_2d=True)
                wave = torchaudio.functional.resample(torch.from_numpy(wave.mean(1)), rate, SAMPLE_RATE)
                audio[clip] = (wave.clamp(-1, 1) * 32767).short().numpy()
            parts.append(rows[COLUMNS])
    table = pd.concat(parts, ignore_index=True)
    assert table.clip_id.is_unique
    table.columns = ["clip_id", "talk", "source", "session", "start", "end", "truth", "publisher_cer"]
    table["talk"] = table.talk.str.rsplit("_", n=1).str[0]  # one church talk, or one day in parliament
    table["source"] = table.source.map(SOURCES)
    table["truth"] = table.truth.map(clean)
    table["seconds"] = [len(audio[c]) / SAMPLE_RATE for c in table.clip_id]

    rng, table["split"] = np.random.default_rng(42), "test"
    for source, rows in table.groupby("source"):
        size = rows.groupby("session").seconds.sum()
        size = size.iloc[rng.permutation(len(size))]
        dev = size.index[size.cumsum() - size / 2 < DEV_SHARE * size.sum()]
        table.loc[rows.index[rows.session.isin(dev)], "split"] = "dev"
    # The same sentence must not help us choose settings and then be tested.
    repeated = (table.split == "dev") & table.truth.isin(table.truth[table.split == "test"])
    table = table[~repeated].sort_values(["source", "session", "talk", "start"])
    table.to_csv(DATA / "clips.csv", index=False)
    np.savez(DATA / "audio.npz", **{c: audio[c] for c in table.clip_id})
    print(table.groupby(["split", "source"]).agg(clips=("clip_id", "size"), sessions=("session", "nunique"), talks=("talk", "nunique"), hours=("seconds", lambda s: s.sum() / 3600),
                                                words=("truth", lambda t: t.str.split().str.len().sum())).round(2), f"\ndropped from dev because repeated in test: {repeated.sum()}")


if __name__ == "__main__":
    main()
