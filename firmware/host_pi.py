"""
Fruit sorter - Raspberry Pi / laptop side.

  pip install ultralytics opencv-python pyserial
  python3 host_pi.py --model best.pt --port /dev/ttyUSB0 --cams 0 2 4

What it does
  1. Keeps the latest frame from each of the 3 USB cameras (one thread per camera).
  2. When the ESP32 prints "TRIG" (fruit under the camera arch) it grabs all 3 frames,
     saves them to ./captures/<n>/cam0.jpg ... (these are also the inputs for the 3-D model),
     runs the YOLO model on each view and fuses the 3 answers.
  3. Sends A (over-ripe), B (ripe) or N (unripe / unsure) back to the ESP32.

Edit CLASS_TO_CMD to match the class names your model was trained with.
"""
import argparse
import os
import threading
import time

import cv2
import serial
from ultralytics import YOLO

CLASS_TO_CMD = {"overripe": "A", "ripe": "B", "unripe": "N"}
MIN_CONF = 0.45


class Cam(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.frame, self.t = None, 0.0
        self.lock = threading.Lock()

    def run(self):
        while True:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = f, time.time()

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


def fuse(results):
    """Worst grade seen from any side wins (one bad side = bad fruit)."""
    severity = {"unripe": 0, "ripe": 1, "overripe": 2}
    best, best_conf = None, 0.0
    for r in results:
        for cls, conf in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            name = r.names[cls]
            if conf < MIN_CONF or name not in severity:
                continue
            if best is None or severity[name] > severity[best]:
                best, best_conf = name, conf
    return best, best_conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best.pt")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--cams", type=int, nargs=3, default=[0, 2, 4])
    args = ap.parse_args()

    model = YOLO(args.model)
    cams = [Cam(i) for i in args.cams]
    for c in cams:
        c.start()
    esp = serial.Serial(args.port, 115200, timeout=0.05)
    os.makedirs("captures", exist_ok=True)
    n = 0
    print("waiting for fruit ...")
    while True:
        line = esp.readline().decode(errors="ignore").strip()
        if line != "TRIG":
            continue
        frames = [c.latest() for c in cams]
        if any(f is None for f in frames):
            esp.write(b"N\n")
            continue
        n += 1
        folder = os.path.join("captures", f"{n:05d}")
        os.makedirs(folder, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(folder, f"cam{i}.jpg"), f)
        results = model(frames, verbose=False)
        grade, conf = fuse(results)
        cmd = CLASS_TO_CMD.get(grade, "N")
        esp.write((cmd + "\n").encode())
        print(f"fruit {n}: {grade} ({conf:.2f}) -> {cmd}")


if __name__ == "__main__":
    main()
