"""YOLO26n finds the objects, a small image-text model (MobileCLIP-S0) names each one and
judges whether it is ripe, raw or rotten.
Needs only numpy, cv2 and onnxruntime."""
import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

FRUIT = ("apple", "tomato", "potato")
TARGETS = ("apple", "tomato", "potato", "stone")


def session(path, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")      # idle threads must not heat the Pi
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


class Yolo:
    def __init__(self, path, threads=2):
        self.s = session(path, threads)
        self.input = self.s.get_inputs()[0].name
        self.h, self.w = self.s.get_inputs()[0].shape[2:]
        names = ast.literal_eval(self.s.get_modelmeta().custom_metadata_map["names"])
        self.names = {i: "stone" if n == "rock" else n for i, n in names.items()}

    def __call__(self, bgr, conf=0.4):
        """[{label, score, box:[x1,y1,x2,y2]}], best first, one box per object."""
        H, W = bgr.shape[:2]
        r = min(self.w / W, self.h / H)
        nw, nh = round(W * r), round(H * r)
        px, py = (self.w - nw) // 2, (self.h - nh) // 2
        img = np.full((self.h, self.w, 3), 114, np.uint8)
        img[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        p = self.s.run(None, {self.input: cv2.dnn.blobFromImage(img, 1 / 255, swapRB=True).astype(np.float32)})[0][0]
        if p.shape[0] == 4 + len(self.names) and p.shape[1] > 6:            # raw head: cx, cy, w, h, class scores
            c, s = p[4:].argmax(0), p[4:].max(0)
            b = np.stack([p[0] - p[2] / 2, p[1] - p[3] / 2, p[0] + p[2] / 2, p[1] + p[3] / 2], 1)
        else:                                                               # end-to-end head: x1, y1, x2, y2, score, class
            b, s, c = p[:, :4], p[:, 4], p[:, 5].astype(int)
        out = []
        for i in np.argsort(-s):
            if s[i] < conf:
                break
            q = np.clip((b[i] - [px, py, px, py]) / r, 0, [W, H, W, H]).round().astype(int).tolist()
            if q[2] - q[0] >= 10 and q[3] - q[1] >= 10 and all(iou(q, o["box"]) < 0.55 for o in out):
                out.append({"label": self.names[int(c[i])], "score": float(s[i]), "box": q})
        return out


class Namer:
    """Says what is inside a box, by comparing the crop with a list of described things (names.npz).
    YOLO's boxes are reliable but it mixes up potatoes, oranges and stones; this does not."""

    def __init__(self, folder, threads=2):
        self.s = session(Path(folder) / "namer.onnx", threads)
        z = np.load(Path(folder) / "names.npz")
        self.names = sorted(set(z["labels"].tolist()))
        self.rows = [np.flatnonzero(z["labels"] == n) for n in self.names]
        self.emb = z["emb"]
        s = np.load(Path(folder) / "states.npz")                            # labels like "apple/rotten"
        pairs = [x.split("/") for x in s["labels"].tolist()]
        self.states = {f: {k: s["emb"][[i for i, x in enumerate(pairs) if x == [f, k]]] for k in sorted({b for a, b in pairs if a == f})} for f in FRUIT}

    def __call__(self, bgr, box):
        """{name: probability}; the name "" means none of the listed things (hand, face, wall, ...)."""
        return self.look(bgr, box)[0]

    def look(self, bgr, box):
        """(names, {fruit: {state: probability}}), both from one run of the model."""
        x1, y1, x2, y2 = box
        r, cx, cy = int(max(x2 - x1, y2 - y1) * 0.6), (x1 + x2) // 2, (y1 + y2) // 2
        c = bgr[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        h, w = c.shape[:2]
        m = max(h, w)
        sq = np.full((m, m, 3), 127, np.uint8)
        sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = c
        t = cv2.dnn.blobFromImage(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), 1 / 255, swapRB=True)
        e = self.s.run(None, {"pixel_values": t.astype(np.float32)})[0][0]
        e = e / np.linalg.norm(e)
        sim = 100 * np.einsum("ij,j->i", self.emb, e)
        names = self._share(self.names, [sim[i].max() for i in self.rows])
        return names, {f: self._share(d, [100 * np.einsum("ij,j->i", m, e).max() for m in d.values()]) for f, d in self.states.items()}

    @staticmethod
    def _share(keys, z):
        p = np.exp(np.array(z) - max(z))
        return dict(zip(keys, (p / p.sum()).tolist()))


WEAK, SURE_WEAK, MAX_WEAK = 0.06, 0.85, 4     # faint boxes are kept only if the naming model is very sure of them


def find(yolo, bgr, conf):
    """Normal boxes, plus a few faint ones marked weak."""
    d = yolo(bgr, min(WEAK, conf))
    out = [o for o in d if o["score"] >= conf]
    for o in d[len(out):]:
        if not any(same(o["box"], k["box"]) for k in out):
            out.append(dict(o, weak=True))
            if sum("weak" in k for k in out) == MAX_WEAK:
                break
    return out


def same(a, b):
    """One box's centre lies inside the other: most likely the same object."""
    inside = lambda p, q: q[0] < (p[0] + p[2]) / 2 < q[2] and q[1] < (p[1] + p[3]) / 2 < q[3]
    return inside(a, b) or inside(b, a)


ROT = {"apple": (0.75, 0.5), "tomato": (0.75, 0.5), "potato": (0.8, 0.65)}      # rotten from the first number, maybe rotten from the second (webcam pictures score lower)


def verdict(label, q):
    """{word, tone, note} for one object."""
    if label not in FRUIT:
        return {"word": label.upper(), "tone": "stone" if label == "stone" else "other", "note": "not a fruit" if label == "stone" else ""}
    if not q:
        return {"word": "CHECKING", "tone": "wait", "note": ""}
    c = q["condition"]
    sure, maybe = ROT[label]
    if c["rotten"] >= maybe:
        return {"word": "ROTTEN" if c["rotten"] >= sure else "MAYBE ROTTEN", "tone": "bad" if c["rotten"] >= sure else "wait", "note": f"rotten {c['rotten']:.0%}"}
    if label == "potato":
        return {"word": "GOOD", "tone": "good", "note": ""}
    return {"word": "RAW", "tone": "warn", "note": "green, looks unripe"} if c["raw"] > c["ripe"] else {"word": "RIPE", "tone": "good", "note": ""}
