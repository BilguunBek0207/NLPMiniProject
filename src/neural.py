"""Day 4: a small neural letter model (LSTM). It reads the letters one by one and says how likely each next letter is.

Run:  .venv/Scripts/python src/neural.py train      learns from data/lm_text.txt -> models/char_lstm (about 20 minutes)
      .venv/Scripts/python src/neural.py compare    bits per letter of the correct text, LSTM against the letter n-gram
The letter n-gram only sees the last 7 letters, and a word it never saw gets a low probability. An LSTM carries a memory
of the whole sentence so far, and it can learn how endings and word parts combine. Both learn from the same text.
"""
import json
import math
import sys
import time

import numpy as np
import torch

from common import DATA, MODELS, RESULTS, read_clips
from ngram import LETTERS, TextModel, folder_of
from text_errors import middle

FOLDER = MODELS / "char_lstm"
TOKENS = "\n" + LETTERS  # 0 = the border between sentences, then the letters
EMBED, HIDDEN, LAYERS = 64, 640, 2
STREAMS, STEPS_BACK, RATE, HELD_OUT, EPOCHS = 256, 200, 2e-3, 0.005, 3


class LetterNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(len(TOKENS), EMBED)
        self.lstm = torch.nn.LSTM(EMBED, HIDDEN, LAYERS, batch_first=True)
        self.out = torch.nn.Linear(HIDDEN, len(TOKENS))

    def forward(self, ids, state=None):
        hidden, state = self.lstm(self.embed(ids), state)
        return self.out(hidden), state


class Scorer:
    """The LSTM inside the beam search. It keeps the memory of every beginning in the beam. A beginning that is one letter
    longer than one before only needs one more LSTM step, and all of them in one 20 ms step are computed together."""

    def __init__(self, model=None, device="cuda"):
        self.model, self.device = model or load(device), device
        self.dtype = next(self.model.parameters()).dtype
        self.column = {c: i for i, c in enumerate(TOKENS)}

    @torch.no_grad()
    def reset(self):
        """A new clip. Row 0 of the memory is empty; the start sees the border between sentences."""
        self.memory = torch.zeros(2, LAYERS, 4096, HIDDEN, dtype=self.dtype, device=self.device)
        self.rows, self.next, self.used = {}, {}, 1
        self.run([""], [0], [0])

    def prepare(self, texts):
        new = [t for t in texts if t not in self.next]
        if new:
            self.run(new, [self.rows[t[:-1]] for t in new], [self.column[t[-1]] for t in new])

    @torch.no_grad()
    def run(self, texts, parents, letters):
        n = len(texts)
        if self.used + n > self.memory.shape[2]:
            self.memory = torch.cat([self.memory, torch.zeros_like(self.memory)], 2)
        index = torch.tensor([parents, letters], device=self.device)
        h, c = self.memory[:, :, index[0]]
        logits, (h, c) = self.model(index[1][:, None], (h.contiguous(), c.contiguous()))
        self.memory[0, :, self.used : self.used + n], self.memory[1, :, self.used : self.used + n] = h, c
        logp = logits[:, 0].float().log_softmax(-1).cpu().numpy()
        for i, t in enumerate(texts):
            self.rows[t], self.next[t] = self.used + i, logp[i]
        self.used += n


def encode(text):
    table = np.full(65536, 255, np.uint8)
    for i, c in enumerate(TOKENS):
        table[ord(c)] = i
    ids = table[np.frombuffer(text.encode("utf-16-le"), np.uint16)]
    assert (ids != 255).all(), "the text has a sign that is not a letter"
    return ids


def load(device="cuda"):
    model = LetterNet()
    model.load_state_dict(torch.load(FOLDER / "model.pt", map_location="cpu"))
    return model.to(device).half().eval()


def train(minutes=None):
    """All sentences in a row, cut into STREAMS long pieces that are read side by side. The memory goes on from one batch to the next."""
    torch.manual_seed(0)
    ids = torch.from_numpy(encode((DATA / "lm_text.txt").read_text(encoding="utf-8")))
    cut = int(len(ids) * (1 - HELD_OUT))
    cut = int((ids[:cut] == 0).nonzero()[-1]) + 1  # the held-out part starts with a new sentence
    held_out, ids = ids[cut:].cuda(), ids[:cut].cuda()
    streams = ids[: len(ids) // STREAMS * STREAMS].view(STREAMS, -1)
    per_epoch = (streams.shape[1] - 1) // STEPS_BACK
    steps = per_epoch * EPOCHS
    model = LetterNet().cuda()
    optimizer = torch.optim.Adam(model.parameters(), RATE)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, s / 100) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler, state, start, seen = torch.amp.GradScaler(), None, time.perf_counter(), []
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {len(ids) / 1e6:.0f}M letters, {EPOCHS} passes of {per_epoch} steps", flush=True)
    for step in range(steps):
        at = step % per_epoch * STEPS_BACK
        if at == 0:
            state = None  # every pass over the text starts with an empty memory
        x = streams[:, at : at + STEPS_BACK + 1].long()
        with torch.autocast("cuda", torch.float16):
            logits, state = model(x[:, :-1], state)
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten())
        state = tuple(s.detach() for s in state)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        seen.append(loss.detach())
        if step % 200 == 0 or step == steps - 1:
            print(f"step {step}: {torch.stack(seen).mean() / math.log(2):.3f} bits per letter, {time.perf_counter() - start:.0f} s", flush=True)
            seen = []
        if minutes and time.perf_counter() - start > minutes * 60:
            print(f"stopped after {step + 1} steps: {(step + 1) * STREAMS * STEPS_BACK / (time.perf_counter() - start):,.0f} letters per second")
            return
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), FOLDER / "model.pt")
    bits = held_out_bits(model.eval(), held_out)
    (FOLDER / "about.json").write_text(json.dumps({"parameters": sum(p.numel() for p in model.parameters()), "letters": len(ids), "steps": steps, "held-out bits per letter": bits, "seconds": round(time.perf_counter() - start)}))
    print(f"held-out text: {bits:.3f} bits per letter, {time.perf_counter() - start:.0f} s")


def finish():
    """Bits per letter on the held-out end of the text, for a model that is already saved."""
    ids = torch.from_numpy(encode((DATA / "lm_text.txt").read_text(encoding="utf-8")))
    cut = int(len(ids) * (1 - HELD_OUT))
    cut = int((ids[:cut] == 0).nonzero()[-1]) + 1
    bits = held_out_bits(load().float(), ids[cut:].cuda())
    (FOLDER / "about.json").write_text(json.dumps({"parameters": sum(p.numel() for p in LetterNet().parameters()), "letters": cut, "held-out bits per letter": bits}))


@torch.no_grad()
def held_out_bits(model, ids):
    """In 64 pieces read side by side: cuDNN cannot read one very long piece."""
    x = ids[: (len(ids) - 1) // 64 * 64 + 1].long()
    x, y = x[:-1].view(64, -1), x[1:].view(64, -1)
    with torch.autocast("cuda", torch.float16):
        logits, _ = model(x)
    return float(torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten()) / math.log(2))


@torch.no_grad()
def score_texts(model, texts, batch=256, device="cuda"):
    """Natural log probability of each text, starting as a new sentence, without the end. Like TextModel.text of the n-gram."""
    out = []
    for at in range(0, len(texts), batch):
        part = [encode(t).astype(np.int64) for t in texts[at : at + batch]]
        longest = max(map(len, part)) + 1
        x = torch.zeros(len(part), longest, dtype=torch.long)
        for i, p in enumerate(part):
            x[i, 1 : len(p) + 1] = torch.from_numpy(p)
        x = x.to(device)
        logp = model(x[:, :-1])[0].float().log_softmax(-1).gather(2, x[:, 1:, None])[..., 0]
        lengths = torch.tensor([len(p) for p in part], device=device)
        out += (logp * (torch.arange(longest - 1, device=device)[None] < lengths[:, None])).sum(1).tolist()
    return np.array(out)


def compare():
    """The same measure as results/why_judges.csv: bits per letter of the scored middle of the correct text."""
    if not (FOLDER / "about.json").exists():
        finish()
    model, char, rows = load(), TextModel(folder_of("char")), []
    for split in ("dev", "test"):
        clips = read_clips(split)
        texts = clips.truth.map(middle)
        texts = texts[(texts != "") & texts.map(set(LETTERS).issuperset)].tolist()  # 19 of 4,226 clips have a Latin or old letter
        letters = sum(map(len, texts)) * math.log(2)
        rows.append({"text": f"old {split} clips", "letter n-gram": -sum(char.text(t) for t in texts) / letters, "LSTM": -score_texts(model, texts).sum() / letters})
    rows = pd.DataFrame(rows).round(3)
    rows.to_csv(RESULTS / "neural_bits.csv", index=False)
    print(rows.to_string(index=False))


if __name__ == "__main__":
    import pandas as pd

    {"train": lambda: train(float(sys.argv[2]) if len(sys.argv) > 2 else None), "compare": compare}[sys.argv[1]]()
