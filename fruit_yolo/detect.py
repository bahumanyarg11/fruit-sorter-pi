"""YOLO26n finds the objects, a small image-text model (MobileCLIP-S0) names each one, and the MobileNet models from the first dashboard judge ripeness.
Needs only numpy, cv2 and onnxruntime."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

FRUIT = ("apple", "potato")
TARGETS = ("apple", "potato", "stone")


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

    def __call__(self, bgr, box):
        """{name: probability}; the name "" means none of the listed things (hand, face, wall, ...)."""
        x1, y1, x2, y2 = box
        r, cx, cy = int(max(x2 - x1, y2 - y1) * 0.6), (x1 + x2) // 2, (y1 + y2) // 2
        c = bgr[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        h, w = c.shape[:2]
        m = max(h, w)
        sq = np.full((m, m, 3), 127, np.uint8)
        sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = c
        t = cv2.dnn.blobFromImage(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), 1 / 255, swapRB=True)
        e = self.s.run(None, {"pixel_values": t.astype(np.float32)})[0][0]
        sim = 100 * np.einsum("ij,j->i", self.emb, e / np.linalg.norm(e))
        z = np.array([sim[i].max() for i in self.rows])
        p = np.exp(z - z.max())
        return dict(zip(self.names, (p / p.sum()).tolist()))


class Quality:
    """Ripeness and rot, from the models already on the Pi (opened read-only)."""

    def __init__(self, folder, threads=2):
        self.m = {}
        for t in ("apple_maturity", "apple_condition", "potato_condition"):
            info = json.loads((Path(folder) / f"{t}.json").read_text())
            self.m[t] = (session(Path(folder) / f"{t}.onnx", threads), info["classes"])

    def _run(self, task, crop):
        s, classes = self.m[task]
        t = cv2.dnn.blobFromImage(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA), 1 / 255, swapRB=True)
        z = s.run(None, {s.get_inputs()[0].name: t.astype(np.float32)})[0].ravel().astype(float)
        e = np.exp(z - z.max())
        return dict(zip(classes, (e / e.sum()).tolist()))

    def __call__(self, bgr, o):
        x1, y1, x2, y2 = o["box"]
        w, h = x2 - x1, y2 - y1
        s = int(max(w, h) * 1.25)                                           # condition photos were trained with some background
        a, b = (x1 + x2) // 2 - s // 2, (y1 + y2) // 2 - s // 2
        big = cv2.copyMakeBorder(bgr, s, s, s, s, cv2.BORDER_REPLICATE)
        res = {"condition": self._run(f"{o['label']}_condition", big[b + s:b + 2 * s, a + s:a + 2 * s])}
        if o["label"] == "apple":
            tight = bgr[y1:y2, x1:x2].copy()
            keep = np.zeros((h, w), np.uint8)                              # grey surround, as in the ripeness training crops
            cv2.ellipse(keep, (w // 2, h // 2), (max(w // 2, 1), max(h // 2, 1)), 0, 0, 360, 1, -1)
            tight[keep == 0] = 127
            res["ripeness"] = self._run("apple_maturity", tight)
        return res


RIPE = {"mature": ("RIPE", "good"), "transitional": ("RIPENING", "warn"), "immature": ("UNRIPE", "warn")}


def verdict(label, q, sure=0.6):
    """{word, tone, note} for one object."""
    if label not in FRUIT:
        return {"word": label.upper(), "tone": "stone" if label == "stone" else "other", "note": "not a fruit" if label == "stone" else ""}
    if not q:
        return {"word": "CHECKING", "tone": "wait", "note": ""}
    top = lambda d: max(d.items(), key=lambda kv: kv[1])
    c, cs = top(q["condition"])
    if c == "rot":
        return {"word": "ROTTEN" if cs >= sure else "MAYBE ROTTEN", "tone": "bad" if cs >= sure else "wait", "note": f"rot {cs:.0%}"}
    # bruise and scab are often wrong on camera pictures, so for apples they are only a hint
    marks = {"bruise": "bruise", "scab": "scab"}.get(c, "") if cs >= sure else ""
    if label == "potato":
        if marks:
            return {"word": "SCAB", "tone": "bad", "note": f"scab {cs:.0%}"}
        return {"word": "GOOD" if cs >= sure else "UNSURE", "tone": "good" if cs >= sure else "wait", "note": f"healthy {cs:.0%}" if c == "healthy" else ""}
    r, rs = top(q["ripeness"])
    if rs < sure:
        return {"word": "UNSURE", "tone": "wait", "note": f"maybe {RIPE[r][0].lower()} {rs:.0%}"}
    word, tone = RIPE[r]
    return {"word": word, "tone": tone, "note": f"{rs:.0%}" + (f", possible {marks}" if marks else "")}
