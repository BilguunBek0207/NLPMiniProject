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
