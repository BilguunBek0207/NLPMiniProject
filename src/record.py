"""Record people who read the new sentences aloud. Everything stays on this computer, in the folder "recordings".

Run:  .venv/Scripts/python src/record.py      then open http://127.0.0.1:8770 in Chrome or Edge
Every reader has a number from 1 to 10, and the program never asks for a name. Number 0 is for trying the page.
After recording, open http://127.0.0.1:8770/check, listen to every clip and correct the text where the reader said something else.
All files of one reader are in one folder (recordings/reader_03), so they are easy to delete when the reader asks for that.
"""
import csv
import io
import json
import re
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import soundfile as sf

from check_sentences import names_in
from common import ROOT
from prepare_text import MONGOLIAN
from text_errors import clean

PORT = 8770
PAGES = {"/": Path(__file__).with_name("record_page.html"), "/check": Path(__file__).with_name("check_page.html")}
FIELDS = ["file", "reader", "part", "number", "kind", "sentence", "marked", "truth", "names", "seconds", "rate", "holes", "microphone", "cleaning", "time"]
CHECKS = ["file", "use", "marked", "truth", "names", "changed", "time"]  # what the reader really said; names are in [brackets]
MIN_SPEECH, MAX_SECONDS, MIN_DB, MAX_BYTES = 1.0, 20, -50, 20_000_000
TRIAL = [("quiet", "Энэ бол бичлэг туршиж үзэх өгүүлбэр юм.", "энэ бол бичлэг туршиж үзэх өгүүлбэр юм"),
         ("noisy", "Микрофон зөв ажиллаж байгааг одоо шалгаж байна.", "микрофон зөв ажиллаж байгааг одоо шалгаж байна")]


class Problem(Exception):
    """Something the reader can fix, such as a recording that is too short."""


def check_sound(body):
    """Refuse a recording that cannot be used, and say how to fix it. Returns (seconds, samples per second)."""
    try:
        audio, rate = sf.read(io.BytesIO(body), dtype="float32", always_2d=True)
    except Exception:
        raise Problem("Бичлэгийг уншиж чадсангүй. Дахин бичнэ үү.") from None
    audio, step = audio.mean(1), rate // 100
    if len(audio) > rate * MAX_SECONDS:
        raise Problem(f"Бичлэг {MAX_SECONDS} секундээс урт байна. Дахин бичнэ үү.")
    if len(audio) < rate * MIN_SPEECH:
        raise Problem("Бичлэг хэт богино байна. Өгүүлбэрийг бүтнээр нь уншаад дараа нь зогсооно уу.")
    if 10 * np.log10((audio**2).mean() + 1e-10) < MIN_DB:
        raise Problem("Дуу бараг сонсогдохгүй байна. Микрофондоо ойртож, чангахан уншина уу.")
    if (np.abs(audio) > 0.99).mean() > 0.001:
        raise Problem("Дуу хэт чанга байна. Микрофоноос бага зэрэг холдоно уу.")
    # A 10 ms step is speech if it is at most 30 dB weaker than the loud steps of this recording.
    level = 10 * np.log10((audio[: len(audio) // step * step].reshape(-1, step) ** 2).mean(1) + 1e-10)
    if (level > np.quantile(level, 0.95) - 30).sum() / 100 < MIN_SPEECH:
        raise Problem("Яриа хэт богино байна. Өгүүлбэрийг бүтнээр нь уншина уу.")
    return round(len(audio) / rate, 2), rate


def count_holes(body):
    """How often the browser lost a little sound: 5 to 100 ms of exact zeros with sound on both sides. A real room is never exactly silent."""
    audio, rate = sf.read(io.BytesIO(body), dtype="int16", always_2d=True)
    sounding = np.flatnonzero(audio.any(1))
    silent = np.diff(sounding) - 1
    return int(((silent >= 0.005 * rate) & (silent <= 0.1 * rate)).sum())


class Recorder:
    def __init__(self, folder, reading_list):
        self.folder, self.tasks = Path(folder), {0: [dict(zip(("part", "sentence", "truth"), t), marked=t[1], number=1, kind="trial", names="") for t in TRIAL]}
        with open(reading_list, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                self.tasks.setdefault(int(row.pop("reader")), []).append(row)
        for reader, tasks in self.tasks.items():
            for t in tasks:
                t.update(reader=reader, file=f"r{reader:02d}_{t['part']}_{int(t['number']):02d}.wav")

    def reader(self, text):
        if not str(text).isdecimal() or int(text) not in self.tasks:
            raise Problem(f"0-ээс {max(self.tasks)} хүртэлх дугаар оруулна уу.")
        return int(text)

    def place(self, reader):
        return self.folder / f"reader_{reader:02d}"

    def rows(self, reader, name="clips"):
        table = self.place(reader) / f"{name}.csv"
        if not table.exists():
            return []
        with open(table, encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def write(self, reader, rows, name="clips", fields=FIELDS):
        new = self.place(reader) / f"{name}.new"
        with open(new, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fields)
            writer.writeheader()
            writer.writerows(rows)
        new.replace(new.with_suffix(".csv"))  # the old table stays complete if the program stops while writing

    def agree(self, reader):
        """Remember that this reader agreed, and when. The signed paper has the name; this file does not."""
        self.place(reader).mkdir(parents=True, exist_ok=True)
        file = self.place(reader) / "consent.txt"
        if not file.exists():
            file.write_text(f"reader {reader} agreed on {datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
        return self.state(reader)

    def state(self, reader):
        done, parts = {r["file"] for r in self.rows(reader)}, {}
        for task in self.tasks[reader]:
            part = parts.setdefault(task["part"], {"done": 0, "total": 0, "next": None})
            part["total"] += 1
            part["done"] += task["file"] in done
            if part["next"] is None and task["file"] not in done:
                part["next"] = {"file": task["file"], "sentence": task["sentence"]}
        return {"reader": reader, "parts": parts}

    def save(self, reader, file, body, microphone="", cleaning=""):
        if not (self.place(reader) / "consent.txt").exists():
            raise Problem("Эхлээд зөвшөөрлөө өгнө үү.")
        rows, task = self.rows(reader), next((t for t in self.tasks[reader] if t["file"] == file), None)
        if task is None or any(r["file"] == file for r in rows):
            raise Problem("Энэ өгүүлбэрийг аль хэдийн хадгалсан байна. Хуудсаа дахин ачаална уу.")
        seconds, rate = check_sound(body)
        (self.place(reader) / file).write_bytes(body)
        self.write(reader, [*rows, task | {"seconds": seconds, "rate": rate, "holes": count_holes(body), "microphone": microphone[:80], "cleaning": cleaning[:80], "time": datetime.now().isoformat(timespec="seconds")}])
        return self.state(reader) | {"seconds": seconds, "holes": count_holes(body)}

    def redo(self, reader):
        """Remove the newest clip of this reader, so that it can be recorded again."""
        rows = self.rows(reader)
        if not rows:
            raise Problem("Хадгалсан бичлэг алга байна.")
        self.write(reader, rows[:-1])
        self.write(reader, [c for c in self.rows(reader, "checks") if c["file"] != rows[-1]["file"]], "checks", CHECKS)
        (self.place(reader) / rows[-1]["file"]).unlink(missing_ok=True)
        return self.state(reader) | {"part": rows[-1]["part"]}

    def readers(self):
        """How many clips every reader has, and how many of them were listened to."""
        found = {r: (len(self.rows(r)), len(self.rows(r, "checks"))) for r in self.tasks}
        return {"readers": [{"reader": r, "clips": n, "checked": c} for r, (n, c) in found.items() if n]}

    def clips(self, reader):
        checks = {c["file"]: c for c in self.rows(reader, "checks")}
        return {"clips": [{k: r[k] for k in ("file", "part", "marked", "holes")} | {"check": checks.get(r["file"])} for r in self.rows(reader)]}

    def check(self, reader, file, use, marked):
        """Save what the reader really said. `use` is False for a clip that cannot be used, for example because the reader stopped."""
        clip, truth = next((r for r in self.rows(reader) if r["file"] == file), None), clean(re.sub(r"[\[\]]", "", marked))
        if clip is None:
            raise Problem("Ийм бичлэг алга байна.")
        if use and not MONGOLIAN.fullmatch(truth):
            raise Problem("Зөвхөн кирилл үсгээр бичнэ үү. Тоог үгээр бичнэ.")
        if re.sub(r"[^\[\]]", "", marked) != "[]" * marked.count("["):
            raise Problem("Нэрийг тэмдэглэсэн [ ] хаалт дутуу байна.")
        row = {"file": file, "use": "yes" if use else "no", "marked": marked.strip(), "truth": truth, "names": names_in(marked),
               "changed": "yes" if truth != clip["truth"] else "no", "time": datetime.now().isoformat(timespec="seconds")}
        self.write(reader, [*(c for c in self.rows(reader, "checks") if c["file"] != file), row], "checks", CHECKS)
        return self.clips(reader)

    def sound(self, file):
        """The bytes of a saved clip, or None."""
        found = re.fullmatch(r"r(\d\d)_(quiet|noisy)_\d\d\.wav", file)
        path = self.place(int(found[1])) / file if found else None
        return path.read_bytes() if path and path.exists() else None


def make_server(recorder, port=PORT):
    lock = threading.Lock()  # one request at a time

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def from_this_page(self):
            """Other websites open in the browser must not be able to talk to this program."""
            allowed = {f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in allowed and (origin is None or urlparse(origin).netloc in allowed)

        def do_GET(self):
            sound = recorder.sound(self.path.removeprefix("/clip/")) if self.path.startswith("/clip/") else None
            if not self.from_this_page() or not (self.path in PAGES or sound):
                return self.send(404, {"problem": "Not found."})
            self.send(200, sound or PAGES[self.path].read_bytes(), "audio/wav" if sound else "text/html")

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not self.from_this_page() or not 0 <= size <= MAX_BYTES:
                self.close_connection = True
                return self.send(403, {"problem": "Not allowed."})
            body, get = self.rfile.read(size), self.headers.get
            try:
                with lock:
                    if self.path == "/readers":
                        return self.send(200, recorder.readers())
                    reader = recorder.reader(get("X-Reader", ""))
                    checked = json.loads(body) if self.path == "/check" else {}
                    actions = {"/clips": lambda: recorder.clips(reader), "/check": lambda: recorder.check(reader, checked["file"], checked["use"], checked["marked"]),
                               "/agree": lambda: recorder.agree(reader), "/redo": lambda: recorder.redo(reader),
                               "/save": lambda: recorder.save(reader, get("X-File", ""), body, get("X-Microphone", ""), get("X-Cleaning", ""))}
                    if self.path not in actions:
                        return self.send(404, {"problem": "Not found."})
                    self.send(200, actions[self.path]())
            except Problem as problem:
                self.send(400, {"problem": str(problem)})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    server = make_server(Recorder(ROOT / "recordings", ROOT / "sentences/reading_list.csv"))
    print(f"Ready: open http://127.0.0.1:{PORT} in Chrome or Edge. Clips are saved in {ROOT / 'recordings'}. To check the clips, open http://127.0.0.1:{PORT}/check. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped. All saved clips are kept.")


if __name__ == "__main__":
    main()
