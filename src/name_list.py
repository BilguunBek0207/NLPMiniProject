"""Day 3: find Mongolian names of people and places without a ready list. Names are written with a capital letter.

Run:  .venv/Scripts/python src/name_list.py      Writes data/names.txt
Every word can have a capital at the start of a sentence, so only words in the middle of a sentence are counted. A word is
called a name if it was seen at least MIN_COUNT times with a capital and at least MIN_SHARE of all times with a capital.
Names that are also normal words (Наран = sun, Бат = strong) are therefore not in the list. Different endings are different words.
Pages that share WINDOW words in a row with our speech data are skipped, as for the n-gram models.
"""
import re
import time
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

from common import DATA, read_clips
from prepare_text import windows
from text_errors import clean

TEXT, LIST = DATA / "fineweb2_mn.txt", DATA / "names.txt"
MIN_COUNT, MIN_SHARE, CHUNK, PROCESSES = 5, 0.9, 16_000_000, 8
SMALL, BIG = "а-яёөү", "А-ЯЁӨҮ"
IN_SENTENCE = re.compile(rf"(?<=[{SMALL},] )[{BIG}{SMALL}]+(?:-[{BIG}{SMALL}]+)*")
NAME = re.compile(rf"[{BIG}][{SMALL}]+")
secret = set()


def count_words(text):
    """(times with a capital, times in small letters) of every word in the middle of a sentence."""
    capital, small = Counter(), Counter()
    for found in IN_SENTENCE.findall(text):
        for word in found.split("-"):
            if NAME.fullmatch(word):
                capital[word.lower()] += 1
            elif word.islower():
                small[word] += 1
    return capital, small


def choose_names(capital, small):
    return sorted(w for w, c in capital.items() if len(w) > 2 and c >= MIN_COUNT and c >= MIN_SHARE * (c + small[w]))


def load_secret():
    clips = read_clips()
    secret.update(*(windows(" ".join(t)) for _, t in clips.groupby("session").truth), *(windows(t) for t in clips.truth))


def count_chunk(begin):
    """Count the pages that start in this piece of the file. Pages are separated by an empty line."""
    capital, small = Counter(), Counter()
    with open(TEXT, "rb") as file:
        file.seek(begin)
        data = file.read(CHUNK)
        while data and not data.endswith(b"\n\n") and (line := file.readline()):
            data += line
    text = data.decode("utf-8", errors="ignore").replace("\r", "")
    pages = text.split("\n\n")
    for page in pages[1:] if begin else pages:  # the first piece belongs to the chunk before
        if secret.isdisjoint(windows(clean(page))):
            for total, new in zip((capital, small), count_words(page)):
                total.update(new)
    return capital, small


@lru_cache
def read_names():
    return frozenset(LIST.read_text(encoding="utf-8").split("\n"))


def main():
    start, capital, small = time.perf_counter(), Counter(), Counter()
    with Pool(PROCESSES, load_secret) as pool:
        for c, s in pool.imap_unordered(count_chunk, range(0, TEXT.stat().st_size, CHUNK)):
            capital.update(c)
            small.update(s)
    names = choose_names(capital, small)
    LIST.write_text("\n".join(names), encoding="utf-8")
    print(f"{len(names)} names from {sum(capital.values()) / 1e6:.1f}M words with a capital, {time.perf_counter() - start:.0f} s")
    print("most frequent:", " ".join(sorted(names, key=lambda w: -capital[w])[:40]))


if __name__ == "__main__":
    main()
