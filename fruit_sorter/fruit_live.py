#!/usr/bin/env python3
"""Live fruit classification dashboard for the Pi 5 + USB webcam.

Runs the FQCAD MobileNetV3 ONNX models (identity -> apple ripeness / condition,
potato condition) on the webcam feed and serves a dashboard:

    http://<pi-address>:8000

Start on the Pi:   ~/fruit_sorter/start_live.sh
Options:           --camera 0 --port 8000 --models models --conf 0.65

When ARMED in the dashboard, each new stable result kicks the paddle via the paddle
server: ripe/good -> one side, unripe/defect/foreign -> the other, then back to centre.
Starts DISARMED.
"""
import argparse
import collections
import glob
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
TASKS = ("identity", "apple_maturity", "apple_condition", "potato_condition")
INPUT = 96  # models were trained on 96x96 RGB crops in [0, 1]


# ----------------------------------------------------------------- models
class Models:
    def __init__(self, folder, threads=2):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sessions, self.classes, self.info = {}, {}, {}
        for task in TASKS:
            onnx, meta = folder / f"{task}.onnx", folder / f"{task}.json"
            if not onnx.is_file():
                continue
            report = json.loads(meta.read_text())
            sess = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
            self.sessions[task] = (sess, sess.get_inputs()[0].name)
            self.classes[task] = report["classes"]
            acc = report.get("test", {}).get("metrics", {}).get("accuracy")
            self.info[task] = {"classes": report["classes"],
                               "architecture": report.get("architecture", "?"),
                               "test_accuracy": round(acc, 3) if acc else None}
        if "identity" not in self.sessions:
            raise SystemExit(f"identity.onnx not found in {folder}")

    @staticmethod
    def tensor(bgr):
        img = cv2.resize(bgr, (INPUT, INPUT), interpolation=cv2.INTER_AREA)
        return cv2.dnn.blobFromImage(img, scalefactor=1 / 255, swapRB=True).astype(np.float32)

    def probs(self, task, tensor):
        sess, name = self.sessions[task]
        logits = sess.run(None, {name: tensor})[0].flatten().astype(np.float64)
        e = np.exp(logits - logits.max())
        return e / e.sum()


# ----------------------------------------------------------------- verdict
COLORS = {"good": "#22c55e", "warn": "#f59e0b", "bad": "#ef4444",
          "info": "#38bdf8", "idle": "#64748b"}


RIPENESS = {"mature": ("RIPE", "good", "ACCEPT"), "transitional": ("RIPENING", "warn", "HOLD"),
            "immature": ("UNRIPE", "info", "REJECT")}


def verdict(res, conf):
    """Headline = item + its main attribute; every head also shown as its own tile."""
    ident = res["identity"]
    item, score = ident["label"], ident["score"]
    tiles = [{"name": "Item", "value": item, "score": score, "tone": "info" if score >= conf else "idle"}]
    if score < conf:
        return {"headline": "UNCERTAIN", "detail": f"looks like {item}? ({score:.0%})",
                "tone": "idle", "decision": "REVIEW", "tiles": tiles}
    if item in ("stone", "plant"):
        return {"headline": "FOREIGN OBJECT", "detail": f"{item} detected ({score:.0%})",
                "tone": "bad", "decision": "REJECT", "tiles": tiles}
    cond = res.get(f"{item}_condition")
    if item == "apple":
        mat = res["apple_maturity"]
        word, tone, decision = RIPENESS[mat["label"]]
        tiles.append({"name": "Ripeness", "value": word.lower(), "score": mat["score"], "tone": tone})
        if cond:
            tiles.append({"name": "Condition", "value": cond["label"], "score": cond["score"],
                          "tone": "good" if cond["label"] == "healthy" else "bad"})
        if mat["score"] < conf:
            return {"headline": "APPLE", "detail": f"ripeness unsure ({mat['label']} {mat['score']:.0%})",
                    "tone": "idle", "decision": "REVIEW", "tiles": tiles}
        return {"headline": f"{word} APPLE", "detail": f"{mat['label']} ({mat['score']:.0%})",
                "tone": tone, "decision": decision, "tiles": tiles}
    tiles.append({"name": "Condition", "value": cond["label"], "score": cond["score"],
                  "tone": "good" if cond["label"] == "healthy" else "bad"})
    if cond["score"] < conf:
        return {"headline": "POTATO", "detail": f"condition unsure ({cond['label']} {cond['score']:.0%})",
                "tone": "idle", "decision": "REVIEW", "tiles": tiles}
    if cond["label"] == "healthy":
        return {"headline": "GOOD POTATO", "detail": f"healthy ({cond['score']:.0%})",
                "tone": "good", "decision": "ACCEPT", "tiles": tiles}
    return {"headline": f"POTATO · {cond['label'].upper()}", "detail": f"{cond['label']} ({cond['score']:.0%})",
            "tone": "bad", "decision": "REJECT", "tiles": tiles}



# ----------------------------------------------------------------- paddle
class Actuator:
    """Moves the paddle through the paddle server (paddle_pi.py on :8765), so all its
    limits apply. One kick = kick_steps steps toward the side, dwell, same steps back."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.cfg = {"armed": False, "accept": "left", "hold": "none", "kick_steps": 1, "kick_deg": 5.0,
                    "dwell_s": 0.8, "cooldown_s": 2.0}
        self.busy = False
        self.last = "-"
        self._next_ok = 0.0
        self._lock = threading.Lock()

    def call(self, cmd, method="POST"):
        import urllib.request
        try:
            req = urllib.request.Request(self.url + "/" + cmd, method=method)
            return json.load(urllib.request.urlopen(req, timeout=3))
        except Exception as e:  # noqa: BLE001
            return {"msg": f"paddle server offline ({e.__class__.__name__})", "offline": True}

    def side_for(self, decision):
        acc = self.cfg["accept"]
        rej = "right" if acc == "left" else "left"
        return {"ACCEPT": acc, "REJECT": rej,
                "HOLD": None if self.cfg["hold"] == "none" else self.cfg["hold"]}.get(decision)

    def trigger(self, decision, force_side=None, ready=True):
        side = force_side or self.side_for(decision)
        if side is None:
            return "stay (no move for this result)"
        if not force_side and not self.cfg["armed"]:
            return f"would go {side} (paddle not armed)"
        if not force_side and not ready:
            return f"would go {side} (set empty background first)"
        with self._lock:
            if self.busy or time.time() < self._next_ok:
                return f"skipped {side} (paddle busy)"
            self.busy = True
        threading.Thread(target=self._kick, args=(side,), daemon=True).start()
        return f"kick {side}"

    def _kick(self, side):
        back = "left" if side == "right" else "right"
        deg = float(self.cfg["kick_deg"])
        try:
            r = self.call(f"rotate?dir={side}&deg={deg:g}")
            msg = r.get("msg", "")
            if msg.startswith("rotated"):
                time.sleep(self.cfg["dwell_s"])
                self.call(f"rotate?dir={back}&deg={deg:g}")
                self.last = f"{time.strftime('%H:%M:%S')} kicked {side} {deg:g} deg and back"
            else:
                self.last = f"{time.strftime('%H:%M:%S')} no kick: {msg}"
        finally:
            print(self.last, flush=True)
            self._next_ok = time.time() + self.cfg["cooldown_s"]
            self.busy = False

    def set(self, q):
        for k in ("accept", "hold"):
            if k in q and q[k] in ("left", "right", "none"):
                self.cfg[k] = q[k]
        if self.cfg["accept"] == "none":
            self.cfg["accept"] = "left"
        if "armed" in q:
            self.cfg["armed"] = q["armed"] in ("1", "true", "on")
        if "kick_steps" in q:
            self.cfg["kick_steps"] = min(max(int(q["kick_steps"]), 1), 20)
        if "kick_deg" in q:
            self.cfg["kick_deg"] = min(max(float(q["kick_deg"]), 1.0), 45.0)
        if "dwell_s" in q:
            self.cfg["dwell_s"] = min(max(float(q["dwell_s"]), 0.2), 5.0)
        return "paddle: " + ", ".join(f"{k}={v}" for k, v in self.cfg.items())

    def state(self):
        return {**self.cfg, "busy": self.busy, "last": self.last, "server": self.call("status", "GET")}


# ----------------------------------------------------------------- engine
class Engine:
    def __init__(self, models, camera, conf, actuator=None, source=None):
        self.m, self.cam_index, self.conf = models, camera, conf
        self.act, self.source = actuator, source
        self.roi_frac = 0.7          # centre square, fraction of frame height
        self.smooth = 5              # frames averaged
        self.background = None       # blurred grey ROI of the empty scene
        self.lock = threading.Lock()
        self.new_jpeg = threading.Condition()
        self.frame = None
        self.jpeg = None
        self.crop_jpeg = None
        self.hist = collections.deque(maxlen=self.smooth)
        self.state = {"camera": "starting", "present": True, "result": None,
                      "verdict": None, "fps": 0.0, "infer_ms": 0.0}
        self.counts = collections.Counter()
        self.events = collections.deque(maxlen=12)
        self.thumbs = {}
        self._event_id = 0
        self._stable = (None, 0)
        self._counted = False
        threading.Thread(target=self._camera_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

    # --- camera -------------------------------------------------------
    def _open(self):
        if self.source:
            img = cv2.imread(self.source)
            if img is not None:
                class Still:
                    def read(_):
                        time.sleep(1 / 30)
                        return True, cv2.resize(img, (640, 480))
                    def release(_):
                        pass
                return Still(), self.source
            cap = cv2.VideoCapture(self.source)
            return (cap, self.source) if cap.isOpened() else (None, None)
        candidates = [self.cam_index] if self.cam_index is not None else \
            [int(p[10:]) for p in sorted(glob.glob("/dev/video*")) if int(p[10:]) < 19]
        for idx in candidates:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                return cap, idx
            cap.release()
        return None, None

    def _camera_loop(self):
        while True:
            cap, idx = self._open()
            if cap is None:
                self.state["camera"] = "not found - plug in the webcam"
                time.sleep(2)
                continue
            self.state["camera"] = idx if isinstance(idx, str) else f"/dev/video{idx}"
            fails = 0
            while fails < 20:
                ok, f = cap.read()
                if not ok:
                    fails += 1
                    time.sleep(0.05)
                    continue
                fails = 0
                with self.lock:
                    self.frame = f
            cap.release()
            self.state["camera"] = "lost - reconnecting"

    # --- helpers ------------------------------------------------------
    def roi_box(self, shape):
        h, w = shape[:2]
        s = int(min(h, w) * self.roi_frac)
        x, y = (w - s) // 2, (h - s) // 2
        return x, y, s

    @staticmethod
    def _grey(img):
        return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 0)

    def set_background(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
        if f is None:
            return "no camera frame yet"
        x, y, s = self.roi_box(f.shape)
        self.background = (self.roi_frac, self._grey(f[y:y + s, x:x + s]))
        self.hist.clear()
        return "empty scene saved - only items placed in the box are classified now"

    def clear_background(self):
        self.background = None
        self.hist.clear()
        return "background cleared - classifying the whole box continuously"

    def _find_item(self, roi):
        """Returns (present, crop, bbox-in-roi). Without a background the whole box is the item."""
        if self.background is None or self.background[0] != self.roi_frac:
            return True, roi, None
        bg = self.background[1]
        if bg.shape != roi.shape[:2]:
            return True, roi, None
        diff = cv2.absdiff(self._grey(roi), bg)
        mask = (diff > 28).astype(np.uint8) * 255
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return False, None, None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 0.02 * roi.shape[0] * roi.shape[1]:
            return False, None, None
        x, y, w, h = cv2.boundingRect(c)
        crop = roi[y:y + h, x:x + w].copy()
        item = np.zeros((h, w), np.uint8)
        cv2.drawContours(item, [c - (x, y)], 0, 1, cv2.FILLED)
        item = cv2.dilate(item, k)
        crop[item == 0] = 127  # same grey fill used in training crops
        return True, crop, (x, y, w, h)

    def _classify(self, crop):
        t = self.m.tensor(crop)
        p = {"identity": self.m.probs("identity", t)}
        item = self.m.classes["identity"][int(np.argmax(p["identity"]))]
        for task in (f"{item}_condition", "apple_maturity" if item == "apple" else None):
            if task and task in self.m.sessions:
                p[task] = self.m.probs(task, t)
        return p

    def _averaged(self):
        out = {}
        tasks = set().union(*[h.keys() for h in self.hist])
        for task in tasks:
            arr = [h[task] for h in self.hist if task in h]
            mean = np.mean(arr, axis=0)
            i = int(np.argmax(mean))
            labels = self.m.classes[task]
            out[task] = {"label": labels[i], "score": float(mean[i]),
                         "probs": {labels[j]: round(float(mean[j]), 4) for j in range(len(labels))}}
        # drop sub-heads that do not belong to the current identity
        item = out["identity"]["label"]
        keep = {"identity", f"{item}_condition"} | ({"apple_maturity"} if item == "apple" else set())
        return {k: v for k, v in out.items() if k in keep}

    def _log_event(self, v, res, crop):
        key = (v["headline"], v["decision"])
        if key == self._stable[0]:
            self._stable = (key, self._stable[1] + 1)
        else:
            self._stable = (key, 1)
            if self.background is None:
                self._counted = False
        if self._counted or self._stable[1] < 6 or v["decision"] == "REVIEW":
            return
        self._counted = True
        self._event_id += 1
        ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (120, 120)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.thumbs[self._event_id] = buf.tobytes()
            for old in [k for k in self.thumbs if k <= self._event_id - 12]:
                del self.thumbs[old]
        self.counts[v["decision"]] += 1
        self.counts["total"] += 1
        paddle = self.act.trigger(v["decision"], ready=self.background is not None) if self.act else "-"
        print(time.strftime("%H:%M:%S"), v["headline"], v["decision"], "->", paddle, flush=True)
        self.events.appendleft({"id": self._event_id, "time": time.strftime("%H:%M:%S"),
                                "headline": v["headline"], "detail": v["detail"],
                                "tone": v["tone"], "decision": v["decision"], "paddle": paddle})

    # --- main processing loop ------------------------------------------
    def _process_loop(self):
        last, fps = time.time(), 0.0
        while True:
            with self.lock:
                f = None if self.frame is None else self.frame.copy()
            if f is None:
                time.sleep(0.1)
                continue
            x, y, s = self.roi_box(f.shape)
            roi = f[y:y + s, x:x + s]
            present, crop, bbox = self._find_item(roi)
            t0 = time.perf_counter()
            if present:
                self.hist.append(self._classify(crop))
                res = self._averaged()
                v = verdict(res, self.conf)
                self._log_event(v, res, crop)
                ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (192, 192)))
                if ok:
                    self.crop_jpeg = buf.tobytes()
            else:
                self.hist.clear()
                self._stable, self._counted = (None, 0), False
                res, v = None, {"headline": "WAITING FOR ITEM", "detail": "place a fruit in the box",
                                "tone": "idle", "decision": "-"}
            infer_ms = (time.perf_counter() - t0) * 1000

            # annotate the live view
            col = tuple(int(COLORS[v["tone"]][i:i + 2], 16) for i in (5, 3, 1))  # hex -> BGR
            cv2.rectangle(f, (x, y), (x + s, y + s), col, 3)
            if bbox:
                bx, by, bw, bh = bbox
                cv2.rectangle(f, (x + bx, y + by), (x + bx + bw, y + by + bh), (255, 255, 255), 1)
            label = v["headline"]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(f, (x, max(y - th - 14, 0)), (x + tw + 16, y), col, -1)
            cv2.putText(f, label, (x + 8, max(y - 8, th)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (15, 15, 15), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1 / max(now - last, 1e-3))
            last = now
            self.state.update(present=present, result=res, verdict=v,
                              fps=round(fps, 1), infer_ms=round(infer_ms, 1))
            if ok:
                with self.new_jpeg:
                    self.jpeg = buf.tobytes()
                    self.new_jpeg.notify_all()
            time.sleep(max(0.0, 1 / 15 - (time.time() - now)))

    def snapshot(self):
        return {**self.state, "counts": dict(self.counts), "events": list(self.events),
                "background_set": self.background is not None, "roi": self.roi_frac,
                "conf": self.conf, "models": self.m.info,
                "paddle": self.act.state() if self.act else None}


# ----------------------------------------------------------------- web
PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fruit Sorter · Live Classification</title>
<style>
:root{--bg:#0b1220;--panel:#111a2e;--line:#1e2a44;--text:#e2e8f0;--mute:#94a3b8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;gap:16px;padding:14px 22px;border-bottom:1px solid var(--line)}
header h1{font-size:19px;margin:0;font-weight:650}header .sub{color:var(--mute);font-size:13px}
.pill{padding:3px 10px;border-radius:99px;background:var(--panel);border:1px solid var(--line);font-size:12px;color:var(--mute)}
.pill b{color:var(--text)}.grow{flex:1}
main{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(320px,1fr);gap:18px;padding:18px 22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}
.video{padding:0;overflow:hidden;position:relative}.video img{width:100%;display:block;background:#000;aspect-ratio:4/3}
.controls{display:flex;flex-wrap:wrap;gap:8px;padding:12px 14px;border-top:1px solid var(--line);align-items:center}
button{background:#1e293b;color:var(--text);border:1px solid #334155;border-radius:9px;padding:8px 12px;font:inherit;font-size:13px;cursor:pointer}
button:hover{background:#273449}button.primary{background:#2563eb;border-color:#2563eb}
label{font-size:13px;color:var(--mute);display:flex;align-items:center;gap:6px}
select,input[type=number]{background:#0b1220;color:#e2e8f0;border:1px solid #334155;border-radius:7px;padding:4px}
#verdict{border-radius:14px;padding:20px;text-align:center;transition:background .25s}
#headline{font-size:38px;font-weight:800;letter-spacing:.5px;color:#0b1220}
#detail{font-size:15px;color:#0b1220cc;margin-top:2px}
#decision{display:inline-block;margin-top:10px;padding:4px 14px;border-radius:99px;background:#0b122033;color:#0b1220;font-weight:700;font-size:13px;letter-spacing:1px}
h3{margin:0 0 10px;font-size:13px;color:var(--mute);text-transform:uppercase;letter-spacing:1px;font-weight:600}
.head{margin-bottom:12px}.head .name{font-size:13px;margin-bottom:4px;color:var(--mute)}
.bar{display:grid;grid-template-columns:96px 1fr 46px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
.track{height:9px;background:#1e293b;border-radius:9px;overflow:hidden}.fill{height:100%;border-radius:9px;background:#64748b;transition:width .25s}
.fill.top{background:#38bdf8}.num{text-align:right;color:var(--mute);font-variant-numeric:tabular-nums}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.stat{background:#0b1220;border:1px solid var(--line);border-radius:10px;padding:10px;text-align:center}
.stat .v{font-size:24px;font-weight:750}.stat .k{font-size:11px;color:var(--mute);letter-spacing:1px}
.events{display:flex;flex-direction:column;gap:8px;max-height:330px;overflow:auto}
.ev{display:flex;gap:10px;align-items:center;background:#0b1220;border:1px solid var(--line);border-radius:10px;padding:6px}
.ev img{width:48px;height:48px;border-radius:7px;object-fit:cover}.ev .t{font-size:12px;color:var(--mute)}
.ev .h{font-weight:650}.dot{width:10px;height:10px;border-radius:50%;flex:none}
.side{display:flex;flex-direction:column;gap:18px}.row2{display:grid;grid-template-columns:1fr 150px;gap:14px;align-items:start}
.crop img{width:150px;height:150px;border-radius:10px;background:#000;object-fit:cover;border:1px solid var(--line)}
.crop .t{font-size:11px;color:var(--mute);text-align:center;margin-top:4px}
#msg{font-size:12px;color:var(--mute)}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><div><h1>Fruit Sorter · Live Classification</h1>
<div class="sub">MobileNetV3 (FQCAD) on Raspberry Pi 5 · webcam → classification → paddle</div></div>
<div class="grow"></div>
<span class="pill">camera <b id="cam">-</b></span>
<span class="pill"><b id="fps">-</b> fps</span>
<span class="pill">model <b id="ms">-</b> ms</span></header>
<main>
<section>
 <div class="card video"><img id="live" src="/stream.mjpg" alt="live camera">
  <div class="controls">
   <button class="primary" onclick="post('/background')">Set empty background</button>
   <button onclick="post('/clear_background')">Clear background</button>
   <button onclick="post('/reset')">Reset counts</button>
   <label>box <input id="roi" type="range" min="0.3" max="1" step="0.05" onchange="post('/settings?roi='+this.value)"></label>
   <label>min conf <input id="conf" type="range" min="0.3" max="0.95" step="0.05" onchange="post('/settings?conf='+this.value)"><span id="confv"></span></label>
   <span id="msg"></span>
  </div></div>
</section>
<section class="side">
 <div id="verdict"><div id="headline">-</div><div id="detail"></div><div id="decision">-</div></div>
 <div class="card"><div class="row2"><div id="heads"></div>
  <div class="crop"><img id="crop" alt=""><div class="t">what the model sees</div></div></div></div>
 <div class="card"><h3>Session</h3><div class="stats">
  <div class="stat"><div class="v" id="c_total">0</div><div class="k">ITEMS</div></div>
  <div class="stat"><div class="v" id="c_ACCEPT" style="color:#22c55e">0</div><div class="k">ACCEPT</div></div>
  <div class="stat"><div class="v" id="c_HOLD" style="color:#f59e0b">0</div><div class="k">RIPENING</div></div>
  <div class="stat"><div class="v" id="c_REJECT" style="color:#ef4444">0</div><div class="k">REJECT</div></div></div></div>
 <div class="card"><h3>Paddle</h3>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
   <button id="armBtn" onclick="post('/paddle_cfg?armed='+(P.armed?0:1))">-</button>
   <label>ripe/good → <select id="acc" onchange="post('/paddle_cfg?accept='+this.value)"><option>left</option><option>right</option></select></label>
   <label>ripening → <select id="hold" onchange="post('/paddle_cfg?hold='+this.value)"><option>none</option><option>left</option><option>right</option></select></label>
   <label>kick ° <input id="ks" type="number" min="1" max="45" style="width:56px" onchange="post('/paddle_cfg?kick_deg='+this.value)"></label>
   <label>motor rpm <input id="sms" type="number" min="1" max="500" style="width:60px" onchange="post('/paddle_set?rpm='+this.value)"></label></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
   <button onclick="post('/kick?dir=left')">Test kick ←</button><button onclick="post('/kick?dir=right')">Test kick →</button>
   <button onclick="post('/paddle/left')">nudge ←</button><button onclick="post('/paddle/right')">nudge →</button>
   <button onclick="post('/paddle/zero')">set centre here</button><button onclick="post('/paddle/stop')">STOP</button></div>
  <div class="t" id="pstat" style="margin-top:8px;font-size:12px;color:#94a3b8">-</div></div>
 <div class="card"><h3>Recent items</h3><div class="events" id="events"><div class="t" style="color:#94a3b8">none yet</div></div></div>
</section></main>
<script>
const TONES=%TONES%;
const NAMES={identity:"Item type",apple_maturity:"Apple ripeness",apple_condition:"Apple condition",potato_condition:"Potato condition"};
let lastEv=-1, roiSet=false, P={}, pSet=false;
async function post(u){const r=await fetch(u,{method:'POST'});const j=await r.json();document.getElementById('msg').textContent=j.msg||'';}
function bars(task,o){let h=`<div class="head"><div class="name">${NAMES[task]||task}</div>`;
 const e=Object.entries(o.probs).sort((a,b)=>b[1]-a[1]);
 for(const [k,v] of e){h+=`<div class="bar"><span>${k}</span><div class="track"><div class="fill ${k==o.label?'top':''}" style="width:${(v*100).toFixed(1)}%"></div></div><span class="num">${(v*100).toFixed(0)}%</span></div>`}
 return h+'</div>'}
async function tick(){try{const s=await (await fetch('/state')).json();
 document.getElementById('cam').textContent=s.camera;document.getElementById('fps').textContent=s.fps;document.getElementById('ms').textContent=s.infer_ms;
 if(!roiSet){document.getElementById('roi').value=s.roi;document.getElementById('conf').value=s.conf;roiSet=true}
 document.getElementById('confv').textContent=Math.round(s.conf*100)+'%';
 const v=s.verdict||{headline:'-',detail:'',tone:'idle',decision:'-'};
 const box=document.getElementById('verdict');box.style.background=TONES[v.tone];
 document.getElementById('headline').textContent=v.headline;document.getElementById('detail').textContent=v.detail;
 document.getElementById('decision').textContent=v.decision=='-'?'IDLE':v.decision;
 let h='';if(s.result){for(const t of ['identity','apple_maturity','apple_condition','potato_condition'])if(s.result[t])h+=bars(t,s.result[t])}
 else h='<div class="t" style="color:#94a3b8">no item in the box</div>';
 document.getElementById('heads').innerHTML=h;
 if(s.present)document.getElementById('crop').src='/crop.jpg?'+Date.now();
 for(const k of ['total','ACCEPT','HOLD','REJECT'])document.getElementById('c_'+k).textContent=s.counts[k]||0;
 if(s.paddle){P=s.paddle;const b=document.getElementById('armBtn');b.textContent=P.armed?'■ DISARM paddle':'▶ ARM paddle';b.className=P.armed?'primary':'';
  const sv=P.server||{};document.getElementById('pstat').textContent=(sv.offline?sv.msg:`angle ${sv.angle>0?'+':''}${sv.angle}° (max ±${sv.max_deg}°) · ${sv.rpm} rpm → 45° = ${Math.round((sv.lag_ms||0)+45/(sv.rpm*6)*1000)} ms`)+(P.busy?' · MOVING':'')+' · last: '+P.last;
  if(!pSet&&!sv.offline){document.getElementById('acc').value=P.accept;document.getElementById('hold').value=P.hold;document.getElementById('ks').value=P.kick_deg;document.getElementById('sms').value=sv.rpm;pSet=true}}
 const top=s.events.length?s.events[0].id:0;
 if(top!==lastEv){lastEv=top;document.getElementById('events').innerHTML=s.events.length?s.events.map(e=>
  `<div class="ev"><img src="/thumb/${e.id}.jpg"><span class="dot" style="background:${TONES[e.tone]}"></span><div><div class="h">${e.headline}</div><div class="t">${e.time} · ${e.detail} · ${e.decision} · ${e.paddle||''}</div></div></div>`).join(''):'<div class="t" style="color:#94a3b8">none yet</div>'}
}catch(e){document.getElementById('cam').textContent='offline'}}
setInterval(tick,300);tick();
</script></body></html>"""


def make_handler(engine):
    page = PAGE.replace("%TONES%", json.dumps(COLORS)).encode()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/state":
                return self._send(200, engine.snapshot())
            if path == "/crop.jpg":
                return self._send(200, engine.crop_jpeg or b"", "image/jpeg")
            if path == "/snapshot.jpg":
                return self._send(200, engine.jpeg or b"", "image/jpeg")
            if path.startswith("/thumb/"):
                try:
                    img = engine.thumbs.get(int(path[7:].split(".")[0]))
                except ValueError:
                    img = None
                return self._send(200 if img else 404, img or b"", "image/jpeg")
            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        with engine.new_jpeg:
                            engine.new_jpeg.wait(timeout=2)
                            jpg = engine.jpeg
                        if not jpg:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            return self._send(404, {"msg": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/background":
                msg = engine.set_background()
            elif u.path == "/clear_background":
                msg = engine.clear_background()
            elif u.path == "/reset":
                engine.counts.clear()
                engine.events.clear()
                msg = "counts reset"
            elif u.path == "/paddle_cfg":
                msg = engine.act.set({k: v[0] for k, v in parse_qs(u.query).items()})
            elif u.path == "/kick":
                side = parse_qs(u.query).get("dir", ["left"])[0]
                msg = engine.act.trigger("TEST", force_side="right" if side == "right" else "left")
            elif u.path.startswith("/paddle/") and u.path[8:] in ("left", "right", "zero", "center", "stop"):
                msg = engine.act.call(u.path[8:]).get("msg", "")
            elif u.path == "/paddle_set":
                q = "&".join(f"{k}={v[0]}" for k, v in parse_qs(u.query).items() if k in ("step_ms", "step_duty", "max_steps", "rpm", "max_deg", "lag_ms"))
                msg = engine.act.call("set?" + q).get("msg", "")
            elif u.path == "/settings":
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                if "roi" in q:
                    engine.roi_frac = min(max(float(q["roi"]), 0.3), 1.0)
                    engine.hist.clear()
                if "conf" in q:
                    engine.conf = min(max(float(q["conf"]), 0.3), 0.95)
                msg = f"box {engine.roi_frac:.2f}, min confidence {engine.conf:.2f}"
            else:
                return self._send(404, {"msg": "not found"})
            print(time.strftime("%H:%M:%S"), u.path, "->", msg, flush=True)
            return self._send(200, {"msg": msg})

        def log_message(self, *a):
            pass

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=None, help="video index (default: first working)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--models", type=Path, default=HERE / "models")
    ap.add_argument("--conf", type=float, default=0.65)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--paddle-url", default="http://127.0.0.1:8765")
    ap.add_argument("--source", help="image/video file instead of the webcam (testing)")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    models = Models(a.models, a.threads)
    engine = Engine(models, a.camera, a.conf, Actuator(a.paddle_url), a.source)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(engine))
    srv.daemon_threads = True
    print(f"fruit dashboard on port {a.port}; models: {list(models.sessions)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
