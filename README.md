# Can a language model fix Mongolian speech-to-text errors?

A small research project modelled on the CS224N 2024 report [Improving speech brain-computer interface with conversation context](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1246/final-reports/256846904.pdf).
The results and explanations are in [report/report.md](report/report.md).

```
sound -> MMS -> letter probabilities -> beam search + n-gram models -> 50 candidates -> GPT picks one -> text
```

## The files, in reading order

| File in `src/` | What it teaches |
|---|---|
| `text_errors.py` | Measuring errors: CER, WER, confidence ranges |
| `acoustic.py` | Speech to letter probabilities with MMS (wav2vec2 + CTC) |
| `ngram.py` | An n-gram language model with Kneser-Ney smoothing, from scratch |
| `beam.py` | CTC greedy decoding and beam search with a language model, from scratch |
| `search.py` | Choosing the weights on dev, then decoding all clips |
| `gpt.py` | Scoring candidates with a small Mongolian GPT, with and without earlier sentences |
| `methods.py` | The final answer of every method, and the spelling dictionary |
| `evaluate.py` | Test results with 95% ranges |
| `analyse.py` | Experiments that ask why a method is better or worse |
| `neural.py` | A small neural letter model (LSTM, 5M parameters), trained on the same text as the n-grams |
| `neural_search.py` | The LSTM inside the beam search, compared with the letter n-gram on dev |
| `final.py` | Freezes the final system on dev, then tests every method once on the old test clips and the new recordings |

## Run it again

You need Windows, Python 3.12 and an NVIDIA graphics card with 6 GB of memory. The data and models are not in Git, because they are large and have their own licences.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python src/download.py speech        also: gpt, text and mms (6.5 GB together, from Hugging Face)
.venv/Scripts/python src/run_all.py                every step, about 1.5 hours
.venv/Scripts/python -m pytest -q tests            checks the code written from scratch
```

`src/run_all.py` lists the steps in order. Each step saves its result, so you can also run one step alone.

## New recordings

The test speech above is only from church talks and parliament. To test everyday speech and names, there are 400 new sentences for 10 people. So far 5 people have read 40 each.

- `sentences/`: 160 everyday, 120 news-style and 120 with names of people and places. Names are in [brackets], so they can be scored apart. The sentences and the people in them are made up.
- `src/check_sentences.py`: checks that no sentence shares six words in a row with the n-gram text, then gives every reader 40 different sentences (`sentences/reading_list.csv`).
- `src/record.py`: the recording page. Open http://127.0.0.1:8770 after starting it. Reader 0 is for trying it. The page shows which microphone it uses. Use the same real microphone for every reader, not a virtual one that removes noise. Close other programs while you record: on a busy computer the browser can lose about 10 ms of sound. The column `holes` in `clips.csv` counts this, and the page asks for a new try.
- http://127.0.0.1:8770/check, in the same program: listen to every clip and correct the text where the reader said something else.
- `src/score_new.py`: tests the unchanged system on the checked clips and scores every word. It needs at least 3 readers who finished all 40 sentences. With 6 or more, the readers are divided into dev and test by lot, once, before any result is seen. With fewer, all of them are test and every choice is made on the old dev clips.

- `src/name_list.py`: makes a list of names from the web text. Names are words that nearly always have a capital in the middle of a sentence.
- `src/protect.py`: tests two ideas against wrong names on the old dev clips: a bonus in the search for words in the list, and keeping the words that MMS was very sure of. Run it after `src/score_new.py`. It writes `results/protect_*.csv` and `results/new_names.csv`.

The recordings stay in `recordings/` on this computer and are never put in Git. Readers have a number, not a name. To delete a reader's recordings, delete the folder `recordings/reader_NN`.

## What comes from where

- **From an earlier project of mine:** the ideas and some code for CER, WER, confidence ranges, running MMS and the recording page. No dataset, score or trained model of it is used.
- **New:** all data, the n-gram models, the beam search, the GPT step and the analysis.
- **Speech model:** [MMS-1b-all](https://huggingface.co/facebook/mms-1b-all) by Meta (CC-BY-NC-4.0).
- **Data:** [WorldSpeech-mn](https://huggingface.co/datasets/btsee/WorldSpeech-mn) (CC-BY-NC-4.0: not for commercial use), [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [Goldfish](https://huggingface.co/goldfish-models/khk_cyrl_full).
