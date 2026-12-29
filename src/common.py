"""Folders, the speech table and saved letter probabilities, shared by all steps."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
MMS = MODELS / "mms-1b-all"  # Meta's speech model, 3.9 GB
SAMPLE_RATE = 16000


def read_clips(split=None):
    """One row per clip: clip_id, talk, source, session, start, end, seconds, truth, split."""
    table = pd.read_csv(DATA / "clips.csv", dtype={"session": str})
    return table if split is None else table[table.split == split].reset_index(drop=True)


def read_probabilities(clip_ids):
    """Log probabilities of every letter in every 20 ms step, saved by acoustic.py."""
    with np.load(DATA / "letter_probabilities.npz") as saved:
        return [saved[c].astype(np.float32) for c in clip_ids]
