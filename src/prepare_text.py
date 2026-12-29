"""Make the text that the n-gram models learn from: clean web sentences, without anything from our speech data.

Run:  .venv/Scripts/python src/prepare_text.py
The talks and debates in our speech data may also be on the web. A language model that has read the correct
answer would look too good. So we remove every page that shares WINDOW words in a row with our transcripts.
"""
import re

from common import DATA, read_clips
from text_errors import clean

TARGET = 120_000_000  # characters to keep
WINDOW = 6
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
MONGOLIAN = re.compile(r"[абвгдеёжзийклмноөпрстуүфхцчшщъыьэюя ]+")


def windows(text):
    words = text.split()
    return {" ".join(words[i : i + WINDOW]) for i in range(len(words) - WINDOW + 1)}


def pages(path):
    lines = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                lines.append(line)
            elif lines:
                yield "".join(lines)
                lines = []


def main():
    clips = read_clips()
    # Neighbouring clips are joined, because a page can share words that cross two clips.
    secret = set().union(*(windows(" ".join(t)) for _, t in clips.groupby("session").truth), *(windows(t) for t in clips.truth))
    seen, kept, removed, total = set(), 0, 0, 0
    with open(DATA / "lm_text.txt", "w", encoding="utf-8", newline="\n") as out:
        for page in pages(DATA / "fineweb2_mn.txt"):
            total += 1
            if not secret.isdisjoint(windows(clean(page))):
                removed += 1
                continue
            for sentence in SENTENCE.split(page):
                sentence = clean(sentence)
                # Numbers and foreign letters are skipped: our transcripts spell every number as words.
                if len(sentence) < 15 or not MONGOLIAN.fullmatch(sentence) or hash(sentence) in seen:
                    continue
                seen.add(hash(sentence))
                out.write(sentence + "\n")
                kept += len(sentence) + 1
            if kept > TARGET:
                break
    print(f"{total} pages read, {removed} removed because they share {WINDOW} words in a row with our speech data")
    print(f"{len(seen)} different sentences, {kept / 1e6:.0f}M characters")


if __name__ == "__main__":
    main()
