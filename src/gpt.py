"""Step 3: a small Mongolian GPT (Goldfish, 125M parameters) says how natural each candidate sentence is.

Run:  .venv/Scripts/python src/gpt.py
An n-gram model sees only the last few letters or words. A GPT reads the whole sentence, and here also what was
said just before. It is too slow to help inside the beam search, so it only scores the finished candidates.
The model is not trained further. It learned from normal text, so we also try a capital at the start.
The clips stop at a random place, so the last word and the end of the sentence are not scored.
"""
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from common import DATA, MODELS, read_clips

CONTEXT_CLIPS = 5  # use up to 5 earlier clips of the same talk


def as_written(text):
    return text[:1].upper() + text[1:]


def without_last_word(text):
    return text.rpartition(" ")[0]


class GPT:
    def __init__(self):
        # PyTorch keeps freed memory for later. Without a limit it grows into normal memory, and that is very slow.
        torch.cuda.set_per_process_memory_fraction(0.75)
        folder = MODELS / "goldfish_mn"
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"), cls_token="[CLS]", sep_token="[SEP]")
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def score(self, texts, contexts=None, batch_tokens=6000):
        """Natural log probability of each text, given its context."""
        encode = lambda items: self.tokenizer(items, add_special_tokens=False).input_ids
        contexts = [[]] * len(texts) if contexts is None else [c[-200:] for c in encode(contexts)]
        rows = [([self.tokenizer.cls_token_id, *c], t) for c, t in zip(contexts, encode(texts))]
        order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
        out, at = np.zeros(len(rows)), 0
        while at < len(order):
            size = 1
            while at + size < len(order) and (size + 1) * sum(map(len, rows[order[at + size]])) <= batch_tokens:
                size += 1
            batch = [rows[i] for i in order[at : at + size]]
            longest = max(len(c) + len(t) for c, t in batch)
            ids, counted = torch.zeros(size, longest, dtype=torch.long), torch.zeros(size, longest, dtype=torch.bool)
            for i, (c, t) in enumerate(batch):
                ids[i, : len(c) + len(t)] = torch.tensor(c + t)
                counted[i, len(c) : len(c) + len(t)] = True
            ids, counted = ids.cuda(), counted.cuda()[:, 1:]
            # Padding is on the right, and a GPT never looks to the right, so no attention mask is needed.
            hidden = self.model.transformer(ids).last_hidden_state[:, :-1][counted]
            logp = -torch.nn.functional.cross_entropy(self.model.lm_head(hidden).float(), ids[:, 1:][counted], reduction="none")
            owner = torch.arange(size, device="cuda")[:, None].expand_as(counted)[counted]
            out[order[at : at + size]] = torch.zeros(size, device="cuda").index_add_(0, owner, logp).cpu().numpy()
            at += size
        return out


def contexts_from(clips, heard):
    """What was heard earlier in the same talk. Never the correct text, because a real system does not have it."""
    out = {}
    for _, talk in clips.sort_values("start").groupby("talk"):
        texts = [as_written(heard[c]) + "..." for c in talk.clip_id]
        out |= {c: " ".join(texts[max(0, i - CONTEXT_CLIPS) : i]) for i, c in enumerate(talk.clip_id)}
    return out


def main():
    gpt, clips, start = GPT(), read_clips(), time.perf_counter()
    table = pd.read_parquet(DATA / "candidates.parquet")
    unique = table.text.drop_duplicates()
    for name, change in (("gpt_plain", without_last_word), ("gpt", lambda t: as_written(without_last_word(t)))):
        table[name] = table.text.map(dict(zip(unique, gpt.score([change(t) for t in unique]))))
    print(f"{len(unique)} different sentences, {time.perf_counter() - start:.0f} s", flush=True)
    for system in ("char", "word", "both"):
        rows = table.system == system
        heard = table[rows & (table["rank"] == 0)].set_index("clip_id").text
        context = table.clip_id[rows].map(contexts_from(clips, heard))
        has = context != ""
        table.loc[rows, "gpt_context"] = table.gpt[rows]
        table.loc[has.index[has], "gpt_context"] = gpt.score(table.text[has.index[has]].map(without_last_word).map(as_written).tolist(), context[has].tolist())
        table.loc[rows, "has_context"] = has
    table.to_parquet(DATA / "candidates_gpt.parquet", index=False)
    print(f"{time.perf_counter() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of GPU memory")


if __name__ == "__main__":
    main()
