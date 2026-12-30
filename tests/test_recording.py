"""Check the recording page's server and the reading list, with made-up sound and a temporary folder."""
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_sentences import problems, read_sentences, shared
from common import ROOT
from record import Recorder, count_holes, make_server
from score_new import read_new, split_readers, tables, whole_errors

LIST = ROOT / "sentences/reading_list.csv"


def sound(seconds=2.0, loud=0.3, rate=48000):
    file = io.BytesIO()
    sf.write(file, loud * np.sin(2 * np.pi * 200 * np.arange(int(seconds * rate)) / rate), rate, format="WAV", subtype="PCM_16")
    return file.getvalue()


@pytest.fixture
def call(tmp_path):
    server = make_server(Recorder(tmp_path, LIST), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, reader, body=b"", **headers):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", body, {"X-Reader": str(reader)} | {k.replace("_", "-"): v for k, v in headers.items()})
        try:
            with urllib.request.urlopen(request) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    yield post
    server.shutdown()
    server.server_close()


def test_save_and_redo(call, tmp_path):
    first = "r03_quiet_01.wav"
    assert call("/save", 3, sound(), X_File=first)[0] == 400  # no consent yet
    assert call("/agree", 3)[1]["parts"]["quiet"] == {"done": 0, "total": 20, "next": {"file": first, "sentence": pd.read_csv(LIST).query("reader == 3").sentence.iloc[0]}}
    status, answer = call("/save", 3, sound(), X_File=first)
    assert status == 200 and answer["seconds"] == 2 and answer["parts"]["quiet"]["done"] == 1
    assert (tmp_path / "reader_03" / first).read_bytes() == sound()
    row = pd.read_csv(tmp_path / "reader_03/clips.csv").iloc[0]
    assert row.truth == pd.read_csv(LIST).query("reader == 3").truth.iloc[0] and row.rate == 48000
    assert call("/save", 3, sound(), X_File=first)[0] == 400  # already there
    assert call("/redo", 3)[1]["parts"]["quiet"]["done"] == 0
    assert not (tmp_path / "reader_03" / first).exists()


@pytest.mark.parametrize("body", [b"not sound", sound(0.5), sound(21), sound(loud=0.0005), sound(loud=1.0)])
def test_bad_recordings_are_refused(call, tmp_path, body):
    call("/agree", 1)
    assert call("/save", 1, body, X_File="r01_quiet_01.wav")[0] == 400
    assert not list(tmp_path.rglob("*.wav"))


def test_lost_sound_is_counted():
    wave, rate = sf.read(io.BytesIO(sound()), dtype="int16")
    wave[rate // 2 : rate // 2 + 480] = 0  # 10 ms
    wave[:4800] = 0  # silence at the start is not a hole
    file = io.BytesIO()
    sf.write(file, wave, rate, format="WAV", subtype="PCM_16")
    assert count_holes(sound()) == 0 and count_holes(file.getvalue()) == 1


def test_only_this_page_may_talk_to_the_server(call):
    assert call("/agree", 1, Origin="https://example.com")[0] == 403
    assert call("/agree", 11)[0] == 400
    assert call("/save", 1, sound(), X_File="../../bad.wav")[0] == 400


def test_reading_list():
    table, sentences = pd.read_csv(LIST, keep_default_na=False), read_sentences()
    assert not problems(sentences)
    assert sorted(table.sentence) == sorted(sentences.sentence)
    assert (table.groupby(["reader", "part"]).size() == 20).all() and table.reader.nunique() == 10
    assert (table.groupby(["reader", "part", "kind"]).size().unstack() == [8, 6, 6]).all().all()


def test_shared_words_are_found():
    table = pd.DataFrame({"truth": ["нэг хоёр гурав дөрөв тав зургаа долоо", "их сайн байна"]})
    assert set(shared(table, ["өө хоёр гурав дөрөв тав зургаа долоо аа", "энэ их сайн байна даа"])) == {"хоёр гурав дөрөв тав зургаа долоо", "их сайн байна"}
    assert not shared(table, ["нэг хоёр гурав дөрөв тав", "их сайн байнаа"])


def test_listening_page(call, tmp_path):
    clip = "r02_quiet_01.wav"
    call("/agree", 2)
    call("/save", 2, sound(), X_File=clip)
    check = lambda use, marked, file=clip: call("/check", 2, json.dumps({"file": file, "use": use, "marked": marked}).encode())
    assert call("/clips", 2)[1]["clips"][0]["check"] is None
    assert check(True, "Энэ [Бат-Эрдэнэ] гуай.")[1]["clips"][0]["check"]["truth"] == "энэ бат эрдэнэ гуай"
    row = pd.read_csv(tmp_path / "reader_02/checks.csv").iloc[0]
    assert (row.use, row.names, row.changed) == ("yes", "бат эрдэнэ", "yes")
    for use, text, file in ((True, "5 хүн", clip), (True, "", clip), (True, "Энэ [Бат гуай", clip), (True, "Энэ", "r02_quiet_02.wav")):
        assert check(use, text, file)[0] == 400
    assert check(False, "")[0] == 200  # a clip that cannot be used needs no text
    assert call("/readers", "")[1] == {"readers": [{"reader": 2, "clips": 1, "checked": 1}]}
    call("/redo", 2)  # a new recording must be listened to again
    assert call("/readers", "")[1] == {"readers": []} and len(pd.read_csv(tmp_path / "reader_02/checks.csv")) == 0


def test_clips_can_be_played_but_nothing_else(call, tmp_path):
    call("/agree", 2)
    call("/save", 2, sound(), X_File="r02_quiet_01.wav")
    base = call.__closure__[0].cell_contents.server_port
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{base}{path}").read()
    assert get("/clip/r02_quiet_01.wav") == sound() and b"<html" in get("/check")
    for path in ("/clip/r02_quiet_02.wav", "/clip/../reader_02/consent.txt", "/clip/clips.csv"):
        with pytest.raises(urllib.error.HTTPError):
            get(path)


def test_unfinished_readers_are_not_scored(call, tmp_path):
    call("/agree", 2)
    call("/save", 2, sound(), X_File="r02_quiet_01.wav")
    clips, missing = read_new(tmp_path)
    assert not len(clips) and missing == ["reader 2: 1 of 40 clips recorded, 1 of them not listened to"]


def test_split_is_made_once(tmp_path):
    file = tmp_path / "split.json"
    for readers, dev in ((range(1, 11), 3), (range(1, 6), 0), (range(1, 7), 2)):
        file.unlink(missing_ok=True)
        split = split_readers(readers, file)
        assert len(split["dev"]) == dev and sorted(split["dev"] + split["test"]) == list(readers)
    with pytest.raises(SystemExit):  # nobody can join after the split
        split_readers(range(1, 8), file)


def test_every_word_of_new_sentences_counts():
    errors = whole_errors(["нэг хоёр гурав"], ["хоёр гурав дөрөв"])
    assert [int(x[0]) for x in errors["WER"]] == [2, 3]
    out = pd.DataFrame({"truth": ["а б", "а б"], "reader": [1, 2], "part": ["quiet", "noisy"], "kind": ["news", "names"], "greedy": ["а", "в г"], "both": ["а б", "а г"], "gpt": ["а б", "а б"]})
    rates, changes = tables(pd.concat([out, out.assign(kind="everyday")]))
    assert rates[rates.clips == "all"].WER.tolist() == [75, 25, 0]
    assert changes[changes.clips == "noisy"]["WER change"].tolist() == [-50, -50]
