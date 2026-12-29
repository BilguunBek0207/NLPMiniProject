"""Download the speech, the small Mongolian GPT, part of the Mongolian web text (about 2.5 GB) and the speech model MMS (3.9 GB).

Run:  .venv/Scripts/python src/download.py speech      (or gpt, or text, or mms)
"""
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download

from common import DATA, MMS, MODELS

TEXT_MB = 700  # how much web text to keep, in millions of UTF-8 bytes


def text():
    """FineWeb2 is one 2.8 GB file, so we read only its first blocks."""
    done, target = 0, DATA / "fineweb2_mn.txt"
    with HfFileSystem().open("datasets/HuggingFaceFW/fineweb-2/data/khk_Cyrl/train/000_00000.parquet") as remote, open(target.with_suffix(".part"), "wb") as out:
        file = pq.ParquetFile(remote)
        for block in range(file.num_row_groups):
            for page in file.read_row_group(block, columns=["text"])["text"].to_pylist():
                line = (page.strip() + "\n\n").encode()  # an empty line ends a page
                done += out.write(line)
            if done > TEXT_MB * 1e6:
                break
    target.with_suffix(".part").replace(target)
    print(f"text: {done / 1e6:.0f} MB from {block + 1} of {file.num_row_groups} blocks")


def main(what):
    if what == "speech":
        print(snapshot_download("btsee/WorldSpeech-mn", repo_type="dataset", local_dir=DATA / "worldspeech_mn"))
    elif what == "gpt":
        print(snapshot_download("goldfish-models/khk_cyrl_full", local_dir=MODELS / "goldfish_mn"))
    elif what == "mms":
        files = ["*.json", "model.safetensors", "adapter.mon.safetensors"]  # only the Mongolian adapter, not all 1,100 languages
        print(snapshot_download("facebook/mms-1b-all", local_dir=MMS, allow_patterns=files))
    else:
        text()


if __name__ == "__main__":
    main(sys.argv[1])
