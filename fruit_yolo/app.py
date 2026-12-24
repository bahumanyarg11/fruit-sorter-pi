#!/usr/bin/env python3
"""Fruit Finder: YOLO26n finds apples, tomatoes, potatoes and stones on the webcam, then ripeness is checked.

    http://<pi-address>:8001        start: ~/fruit_yolo/start.sh   stop: ~/fruit_yolo/stop.sh

This program never moves the motor and never touches the first dashboard (port 8000).
A webcam can only have one owner: if it is free, this program uses it directly; if the first
dashboard has it, this program reads that dashboard's picture, and takes the webcam over by
itself once the dashboard is stopped. /raw.mjpg shares the plain picture with other programs.
"""
import argparse
import collections
import glob
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

from detect import FRUIT, SURE_WEAK, TARGETS, Namer, Yolo, find, iou, verdict

HERE = Path(__file__).resolve().parent
FIRST = "http://127.0.0.1:8000"            # the first dashboard


class Camera:
    def __init__(self, source=None):
        self.source, self.frame, self.jpeg, self.n = source, None, None, 0
        self.status, self.shared = "starting", False
        self.new = threading.Condition()
        self.raw_viewers = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        self.shared = False
        if self.source:
            return cv2.VideoCapture(self.source)
        for p in sorted(glob.glob("/dev/video[0-9]")):
            cap = cv2.VideoCapture(p, cv2.CAP_V4L2)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.read()[0]:
                    return cap
            cap.release()
        try:                                  # busy: read the first dashboard's picture, if it owns the webcam
            if str(json.load(urlopen(f"{FIRST}/state", timeout=3)).get("camera")).startswith("/dev/"):
                cap = cv2.VideoCapture(f"{FIRST}/stream.mjpg")
                self.shared = cap.isOpened()
                return cap
        except (OSError, ValueError):
            pass
        return None

    def _loop(self):
        while True:
            cap, bad = self._open(), 0
            if cap is None or not cap.isOpened():
                self.status = "Webcam not found, or another program is using it"
                self.frame = None
                time.sleep(2)
                continue
            while bad < 20:
                ok, f = cap.read()
                if not ok:
                    bad += 1
                    time.sleep(0.05)
                    continue
                bad = 0
                jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes() if self.raw_viewers else None
                with self.new:
                    self.frame, self.jpeg, self.n, self.status = f, jpg, self.n + 1, "ok"
                    self.new.notify_all()
                if self.source:
                    time.sleep(1 / 30)
            cap.release()
            self.frame, self.status = None, "Webcam lost, reconnecting"


def blend(old, new, k=0.35):
    if not old:
        return new
    return {t: {c: old[t][c] * (1 - k) + new[t][c] * k for c in new[t]} for t in new}


SURE = 0.5          # a name needs at least this probability to be shown


class Tracker:
    """Keeps each object's identity between frames, so labels do not flicker and nothing is counted twice."""

    def __init__(self):
        self.tracks, self.next, self.log = [], 1, collections.deque(maxlen=200)

    def update(self, dets, frame, namer):
        free, now = list(self.tracks), []
        for d in dets:
            t = max(free, key=lambda t: iou(t["box"], d["box"]), default=None)
            if t is None or iou(t["box"], d["box"]) < 0.2:
                t = {"id": self.next, "p": None, "named": 0, "due": 0, "hits": 0, "label": "", "q": None, "entry": None}
                self.next += 1
                self.tracks.append(t)
            else:
                free.remove(t)
            t["hits"] += 1
            t["miss"] = 0
            t["box"], t["weak"] = d["box"], d.get("weak", False)
            now.append(t)
        # naming is the slow part: at most two objects per picture, new ones first, settled ones only now and then
        for t in sorted((t for t in now if t["hits"] >= t["due"]), key=lambda t: t["named"])[:2]:
            p, state = namer.look(frame, t["box"])
            t["p"] = {k: t["p"][k] * 0.6 + p[k] * 0.4 for k in p} if t["p"] else p
            t["named"] += 1
            changed = max(p, key=p.get) != t["label"]            # maybe swapped for something else: look again at once
            t["due"] = t["hits"] + (1 if t["named"] < 3 or changed else 8)
            label = max(t["p"], key=t["p"].get)
            t["score"] = t["p"][label]
            if t["score"] < SURE or t["weak"] and not t["label"] and (label not in TARGETS or t["score"] < SURE_WEAK):
                label = ""
            if label != t["label"]:
                t["label"], t["q"] = label, None
                if label and t["entry"] and t["entry"]["label"] != label:
                    t["entry"], t["id"], self.next = None, self.next, self.next + 1      # another object in the same place
            if label in FRUIT:
                new, old = state[label], (t["q"] or {}).get("condition")
                if old and max(new, key=new.get) != max(old, key=old.get):       # looks different now, maybe another item: look again at once
                    t["due"] = t["hits"] + 1
                t["q"] = blend(t["q"], {"condition": new})
        for t in now:
            t["v"] = verdict(t["label"], t["q"])
            if t["label"] in TARGETS and t["named"] >= 3:
                self._record(t, frame)
        for t in free:
            t["miss"] += 1
        self.tracks = [t for t in self.tracks if t["miss"] <= (4 if t["hits"] > 3 else 0)]

    def _record(self, t, frame):
        e = t["entry"]
        if e is None:
            e = {"id": t["id"], "time": time.strftime("%H:%M:%S"), "label": None}
        if (e["label"], e.get("word")) != (t["label"], t["v"]["word"]):
            x1, y1, x2, y2 = t["box"]
            c = frame[y1:y2, x1:x2]
            e["thumb"] = cv2.imencode(".jpg", cv2.resize(c, (96, 96)))[1].tobytes()
            e["v"] = e.get("v", 0) + 1
        e.update(label=t["label"], word=t["v"]["word"], tone=t["v"]["tone"], note=t["v"]["note"])
        if t["entry"] is None:               # listed only once complete: other threads read this log
            t["entry"] = e
            self.log.appendleft(e)


def public(d):
    return {k: d[k] for k in ("id", "label", "score", "box", "v", "q") if k in d}


class Engine:
    def __init__(self, cam, yolo, namer, conf):
        self.cam, self.yolo, self.namer, self.conf = cam, yolo, namer, conf
        self.tracker, self.lock = Tracker(), threading.Lock()
        self.new, self.n, self.jpeg, self.state = threading.Condition(), 0, None, {}
        self.ms = self.fps = 0.0
        self.seen = 0.0                      # last time somebody was watching
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                self._loop()
            except Exception:  # noqa: BLE001  one bad frame must not stop the page
                traceback.print_exc()
                time.sleep(0.5)

    def _loop(self):
        last_n, last = -1, time.monotonic()
        while True:
            with self.cam.new:
                self.cam.new.wait_for(lambda: self.cam.n != last_n, timeout=1)
                f, n = self.cam.frame, self.cam.n
            if f is None or n == last_n:
                self._publish(None)
                continue
            last_n, t0 = n, time.monotonic()
            with self.lock:
                dets = find(self.yolo, f, self.conf)
                self.tracker.update(dets, f, self.namer)
            ms = (time.monotonic() - t0) * 1000
            self.ms += (ms - self.ms) * (0.2 if self.ms else 1)
            self._publish(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes())
            now = time.monotonic()
            self.fps += (1 / max(now - last, 1e-3) - self.fps) * 0.2
            last = now
            time.sleep(0.02 if now - self.seen < 5 else 1.0)      # nobody watching: rest, keeps the Pi cool

    def _publish(self, jpg):
        items = [public(t) for t in self.tracker.tracks if t["miss"] == 0 and t["named"] >= 2 and t["label"]]
        with self.new:
            self.jpeg, self.n = jpg, self.n + 1
            self.state = {"n": self.n, "camera": self.cam.status, "shared": self.cam.shared, "items": items, "ms": round(self.ms), "fps": round(self.fps, 1)}
            self.new.notify_all()

    def photo(self, data):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        k = 1280 / max(img.shape[:2])
        if k < 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        with self.lock:
            items = []
            for d in find(self.yolo, img, self.conf)[:12]:
                p, state = self.namer.look(img, d["box"])
                d["label"] = max(p, key=p.get)
                d["score"] = p[d["label"]]
                if d["label"] in TARGETS and d["score"] >= SURE_WEAK if d.get("weak") else d["label"] and d["score"] >= SURE:
                    d["q"] = {"condition": state[d["label"]]} if d["label"] in FRUIT else None
                    items.append(d)
            for i, d in enumerate(items):
                d["id"] = i + 1
                d["v"] = verdict(d["label"], d["q"])
        return {"w": img.shape[1], "h": img.shape[0], "items": items}

    def history(self):
        log = list(self.tracker.log)
        count = collections.Counter(e["label"] for e in log)
        words = collections.Counter(f"{e['label']} {e['word']}" for e in log)
        temp = None
        try:
            temp = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000)
        except OSError:
            pass
        return {"count": count, "words": words, "temp": temp, "conf": self.conf,
                "log": [{k: v for k, v in e.items() if k != "thumb"} for e in log[:24]]}


def handler(eng):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send(self, code, body=b"", kind="application/json", **head):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", **head}.items():
                self.send_header(k.replace("_", "-"), str(v))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/frame":            # picture and its boxes together, so they always match
                eng.seen = time.monotonic()
                after = int(q.get("after", 0)) if q.get("after", "0").isdigit() else 0
                with eng.new:
                    eng.new.wait_for(lambda: eng.n != after, timeout=3)
                    jpg, st = eng.jpeg, eng.state
                return self.send(200, jpg or b"", "image/jpeg", X_State=json.dumps(st))
            if u.path == "/history":
                return self.send(200, eng.history())
            if u.path.startswith("/thumb/"):
                for e in list(eng.tracker.log):
                    if str(e["id"]) == u.path[7:]:
                        return self.send(200, e["thumb"], "image/jpeg")
            if u.path == "/raw.mjpg":
                return self.raw()
            return self.send(404, {"msg": "not found"})

        def raw(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            cam, n = eng.cam, -1
            cam.raw_viewers += 1
            try:
                while True:
                    with cam.new:
                        cam.new.wait_for(lambda: cam.n != n, timeout=2)
                        n, j = cam.n, cam.jpeg
                    if j:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
            except OSError:
                pass
            finally:
                cam.raw_viewers -= 1

        def do_POST(self):
            u = urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if size > 25_000_000:
                self.close_connection = True
                return self.send(413, {"msg": "Photo is too large (25 MB limit)"})
            body = self.rfile.read(size)
            if u.path == "/photo":
                r = eng.photo(body)
                return self.send(200, r) if r else self.send(400, {"msg": "That file is not a photo I can read"})
            if u.path == "/reset":
                eng.tracker.log.clear()
                for t in eng.tracker.tracks:
                    t["entry"] = None
                return self.send(200, {"msg": "cleared"})
            if u.path == "/conf":
                try:
                    eng.conf = min(max(float(parse_qs(u.query)["v"][0]), 0.15), 0.9)
                except (KeyError, ValueError):
                    return self.send(400, {"msg": "bad value"})
                return self.send(200, {"conf": eng.conf})
            return self.send(404, {"msg": "not found"})

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model", default=str(HERE / "models/fruit26n.onnx"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--source", help="video or stream instead of the webcam")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    eng = Engine(Camera(a.source), Yolo(a.model, a.threads), Namer(Path(a.model).parent, a.threads), a.conf)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), handler(eng))
    srv.daemon_threads = True
    print(f"Fruit Finder on port {a.port}, model {Path(a.model).name}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
