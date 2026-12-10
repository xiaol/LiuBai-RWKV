"""LiuBai listening room. One process, one GPU, no extra packages.

    ./run.sh
    HOST=0.0.0.0 PORT=7860 STUDIO_TOKEN=secret ./run.sh
"""
import json
import os
import re
import shutil
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from engine import Cancelled, Engine, length_prior
from paths import ROOT
from prep import SpecError, prepare

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
SONG_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}")
TAKE = re.compile(r"take\d+\.flac")


def env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser()


class Hub:
    def __init__(self):
        self.ckpt = env_path("STUDIO_CKPT", ROOT / "ckpt" / "M_ema_s340000.pt")
        ssd = Path("/run/media/xiaol/B214449214445C0B/rwkv_music/studio")
        default_data = ssd if ssd.parent.is_dir() else HERE / "data"
        self.data = env_path("STUDIO_DATA", default_data)
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "songs").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.phase = "loading"
        self.message = "Loading the checkpoint onto the GPU"
        self.error = ""
        self.gpu = ""
        self.step = None
        self.job = None
        self.queue = __import__("queue").Queue()
        self.engine = None
        self._spl = (None, None)
        threading.Thread(target=self._worker, name="studio-gpu", daemon=True).start()

    def _worker(self):
        try:
            self.engine = Engine(self.ckpt, self.data)
            self.engine.load()
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.phase = "error"
                self.error = str(e)
                self.message = "The model did not load"
            return
        with self.lock:
            self.phase = "ready"
            self.message = "Ready"
            self.gpu = self.engine.gpu
            self.step = self.engine.step
            print(f"ready  {self.gpu}  step {self.step}  {self.ckpt.name}", flush=True)
        while True:
            spec, job = self.queue.get()
            self._run(spec, job)

    def _run(self, spec, job):
        def progress(phase, message, block=0, blocks=0):
            with self.lock:
                job["phase"] = phase
                job["message"] = message
                job["block"] = block
                job["blocks"] = blocks

        try:
            meta = self.engine.generate(spec, progress, job["cancel"].is_set)
        except Cancelled:
            with self.lock:
                job.update(phase="cancelled", message="Stopped")
                self.phase = "ready"
                self.message = "Ready"
            return
        except Exception as e:
            traceback.print_exc()
            oom = type(e).__name__ == "OutOfMemoryError"
            with self.lock:
                job.update(phase="error", error=str(e), message="The song failed")
                if oom:
                    self.phase = "error"
                    self.error = "The GPU ran out of memory. Restart the studio and try one variation."
                    self.message = "Out of GPU memory"
                else:
                    self.phase = "ready"
                    self.message = "Ready"
            return
        with self.lock:
            job.update(phase="done", song_id=meta["id"], message="Ready to play",
                       block=job["block"], blocks=job["blocks"] or job["block"])
            self.phase = "ready"
            self.message = "Ready"

    def snapshot(self):
        with self.lock:
            job = None
            if self.job:
                job = {k: self.job.get(k) for k in
                       ("id", "phase", "message", "block", "blocks", "error", "song_id")}
            shelf_spl = self.shelf_spl()
            return dict(phase=self.phase, message=self.message, error=self.error,
                        gpu=self.gpu, ckpt=self.ckpt.name, step=self.step, job=job,
                        shelf_spl=round(shelf_spl, 3) if shelf_spl else None)

    def shelf_spl(self):
        """The shelf's median seconds per letter, recomputed when a song lands.

        /api/status is polled every 0.8 s, so the walk over every meta.json is
        cached against the shelf directory's mtime.
        """
        shelf = self.data / "songs"
        try:
            stamp = shelf.stat().st_mtime
        except OSError:
            return None
        if self._spl[0] != stamp:
            self._spl = (stamp, length_prior(self.data))
        return self._spl[1]

    def submit(self, spec):
        with self.lock:
            if self.phase == "loading":
                return 503, {"error": "The model is still loading."}
            if self.phase == "error":
                return 500, {"error": self.error or "The studio hit an error. Restart it."}
            if self.phase != "ready":
                return 409, {"error": "A song is already being made."}
            job = dict(id=os.urandom(4).hex(), phase="queued", message="Waiting for the GPU",
                       block=0, blocks=0, error="", song_id="", cancel=threading.Event())
            self.phase = "busy"
            self.message = "Making a song"
            self.job = job
        self.queue.put((spec, job))
        return 202, {"job_id": job["id"]}

    def cancel(self):
        with self.lock:
            if self.job and self.phase == "busy":
                self.job["cancel"].set()
                self.job["message"] = "Stopping"
                return True
        return False

    def songs(self):
        out = []
        for p in sorted((self.data / "songs").glob("*/meta.json"), reverse=True):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        out.sort(key=lambda s: s.get("created", ""), reverse=True)
        return out

    def song(self, sid):
        if not SONG_ID.fullmatch(sid):
            return None
        p = self.data / "songs" / sid / "meta.json"
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def delete(self, sid):
        if not SONG_ID.fullmatch(sid):
            return False
        d = (self.data / "songs" / sid).resolve()
        root = (self.data / "songs").resolve()
        if d.parent != root or not d.is_dir():
            return False
        shutil.rmtree(d)
        return True

    def audio(self, sid, name):
        if not SONG_ID.fullmatch(sid) or not TAKE.fullmatch(name):
            return None
        p = (self.data / "songs" / sid / name).resolve()
        root = (self.data / "songs").resolve()
        if root not in p.parents or not p.is_file():
            return None
        return p


def brief(meta):
    takes = []
    for t in meta.get("takes") or []:
        takes.append({k: t.get(k) for k in ("file", "seed", "end", "dur", "score", "best")})
    keep = ("id", "created", "title", "style", "instrumental", "lang", "ckpt", "ckpt_step",
            "cfg", "adv_temp", "adv_mode", "adv_temp_end", "spl")
    return {**{k: meta.get(k) for k in keep}, "takes": takes}


class App(BaseHTTPRequestHandler):
    hub = None
    token = os.environ.get("STUDIO_TOKEN", "")
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith("2"):
            return
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def _auth(self):
        if not self.token:
            return True
        return self.headers.get("Authorization") == f"Bearer {self.token}"

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise SpecError("That request is too large.")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            raise SpecError("The request was not JSON.") from None

    def _static(self, name, ctype):
        path = (STATIC / name).resolve()
        if STATIC.resolve() not in path.parents and path != STATIC.resolve():
            self.send_error(404)
            return
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _file(self, path, download):
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range") if not download else None
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not m or (m.group(1) == "" and m.group(2) == ""):
                self.send_error(416)
                return
            if m.group(1) == "":
                start = max(0, size - int(m.group(2)))
            else:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "audio/flac")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = length
            while left:
                chunk = f.read(min(256 * 1024, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._auth() and urlparse(self.path).path != "/api/health":
            self._json(401, {"error": "Sign in with the studio token."})
            return
        u = urlparse(self.path)
        path = unquote(u.path)
        if path in ("/", "/index.html"):
            self._static("index.html", "text/html; charset=utf-8")
        elif path == "/studio.css":
            self._static("studio.css", "text/css; charset=utf-8")
        elif path == "/studio.js":
            self._static("studio.js", "text/javascript; charset=utf-8")
        elif path == "/api/health":
            self._json(200, {"ok": True})
        elif path == "/api/status":
            self._json(200, self.hub.snapshot())
        elif path == "/api/songs":
            self._json(200, {"songs": [brief(s) for s in self.hub.songs()]})
        elif path.startswith("/api/songs/"):
            meta = self.hub.song(path[len("/api/songs/"):])
            self._json(200, meta) if meta else self._json(404, {"error": "No such song."})
        elif path.startswith("/audio/"):
            parts = path.split("/")
            if len(parts) != 4:
                self.send_error(404)
                return
            audio = self.hub.audio(parts[2], parts[3])
            if not audio:
                self.send_error(404)
                return
            download = "download" in parse_qs(u.query)
            self._file(audio, download)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._auth():
            self._json(401, {"error": "Sign in with the studio token."})
            return
        path = urlparse(self.path).path
        try:
            if path == "/api/generate":
                spec = prepare(self._read_json())
                code, obj = self.hub.submit(spec)
                self._json(code, obj)
            elif path == "/api/cancel":
                self._json(200, {"ok": self.hub.cancel()})
            else:
                self.send_error(404)
        except SpecError as e:
            self._json(400, {"error": str(e)})

    def do_DELETE(self):
        if not self._auth():
            self._json(401, {"error": "Sign in with the studio token."})
            return
        path = urlparse(self.path).path
        if not path.startswith("/api/songs/"):
            self.send_error(404)
            return
        ok = self.hub.delete(path[len("/api/songs/"):])
        self._json(200, {"ok": ok}) if ok else self._json(404, {"error": "No such song."})


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    App.hub = Hub()
    App.token = os.environ.get("STUDIO_TOKEN", "")
    if host not in ("127.0.0.1", "localhost", "::1") and not App.token:
        print("warning: listening beyond localhost with no STUDIO_TOKEN", flush=True)
    try:
        httpd = ThreadingHTTPServer((host, port), App)
    except OSError as e:
        raise SystemExit(f"cannot listen on {host}:{port} ({e})") from e
    print(f"LiuBai listening room  http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)


if __name__ == "__main__":
    main()
