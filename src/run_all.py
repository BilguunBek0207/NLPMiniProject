"""Run the whole project again, from the downloaded files to the figures. Takes about 1.5 hours.

Run:  .venv/Scripts/python src/run_all.py
The downloads must be there first (src/download.py). Steps that do not need each other run at the same time.
What the steps print is saved in data/logs.
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import DATA, ROOT

LOGS = DATA / "logs"


def run(step):
    start, name = time.perf_counter(), step.replace(" ", "_").replace(".py", "")
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, "-X", "utf8", ROOT / "src" / step.split()[0], *step.split()[1:]], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    print(f"{'ok    ' if code == 0 else 'FAILED'} {time.perf_counter() - start:5.0f} s  {step}", flush=True)
    if code:
        raise SystemExit(f"{step} stopped with an error, see {LOGS / name}.log")


def chain(*steps):
    for step in steps:
        run(step)


def together(*chains):
    with ThreadPoolExecutor() as pool:
        for done in [pool.submit(chain, *c) for c in chains]:
            done.result()


def main():
    LOGS.mkdir(exist_ok=True)
    chain("prepare_speech.py")
    together(["acoustic.py"], ["prepare_text.py", "ngram.py word 3 1", "ngram.py char 8 1", "ngram.py word 3 0.1", "ngram.py char 8 0.1", "ngram.py word 3 0.01", "ngram.py char 8 0.01", "name_list.py"])
    chain("search.py tune", "search.py decode")
    chain("gpt.py", "methods.py", "evaluate.py", "analyse.py why", "analyse.py timing", "analyse.py text_size", "figures.py")
    chain("neural.py train", "neural.py compare", "neural_search.py")  # day 4, about 45 minutes


if __name__ == "__main__":
    main()
