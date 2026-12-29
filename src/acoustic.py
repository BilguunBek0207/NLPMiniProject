"""Step 1 of the pipeline: MMS turns sound into letter probabilities. We save them once and reuse them for every method.

Run:  .venv/Scripts/python src/acoustic.py
MMS is a wav2vec2 network with a CTC output: every 20 ms it gives a probability for each letter, and for "blank"
(no new letter). It was trained by Meta and is not trained further here.
"""
import time

import numpy as np
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from common import DATA, MMS, SAMPLE_RATE, read_clips

LETTERS = " абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя"  # column 0 is blank, then these
SAME = {"ѳ": "ө", "õ": "ө"}  # other ways to write the same letter


def fold(probabilities, vocabulary):
    """Keep blank and the Mongolian letters. Digits, Latin letters and punctuation cannot be in the correct text, so they count as blank."""
    out = torch.zeros(len(probabilities), len(LETTERS) + 1, device=probabilities.device)
    for token, column in vocabulary.items():
        letter = " " if token == "|" else SAME.get(token, token)
        out[:, LETTERS.index(letter) + 1 if len(letter) == 1 and letter in LETTERS else 0] += probabilities[:, column]
    return out


class Listener:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(MMS, target_lang="mon")
        self.model = Wav2Vec2ForCTC.from_pretrained(MMS, target_lang="mon", ignore_mismatched_sizes=True, dtype=torch.float16).cuda().eval()
        self.vocabulary = self.processor.tokenizer.get_vocab()

    @torch.inference_mode()
    def __call__(self, audio):
        """Sound at 16 kHz -> (log probabilities of our letters in every 20 ms step, the text that MMS itself would write)."""
        values = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
        logits = self.model(values.cuda().half()).logits[0].float()
        return fold(logits.softmax(-1), self.vocabulary).clamp_min(1e-8).log().half().cpu().numpy(), self.processor.decode(logits.argmax(-1))


def main():
    listen = Listener()
    clips, saved, released, start = read_clips(), {}, [], time.perf_counter()
    with np.load(DATA / "audio.npz") as audio:
        for i, clip in enumerate(clips.clip_id):  # one at a time, to save memory and avoid padding
            saved[clip], text = listen(audio[clip].astype(np.float32) / 32768)
            released.append(text)
            if i % 500 == 0:
                print(f"{i} of {len(clips)} clips, {time.perf_counter() - start:.0f} s", flush=True)
    np.savez(DATA / "letter_probabilities.npz", **saved)
    clips[["clip_id"]].assign(heard=released).to_csv(DATA / "mms_as_released.csv", index=False)
    print(f"done: {clips.seconds.sum() / 3600:.1f} hours of speech in {time.perf_counter() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of GPU memory")


if __name__ == "__main__":
    main()
