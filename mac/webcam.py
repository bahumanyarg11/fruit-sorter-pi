#!/usr/bin/env python3
"""Fruit Finder on a Mac, using the built-in webcam. Only this Mac can open the page (http://localhost:8001)."""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fruit_yolo"))
import app

real = cv2.VideoCapture
ok = False
for _ in range(60):                       # the first try makes macOS ask for camera permission; wait for the answer
    c = real(0)
    ok = c.isOpened() and c.read()[0]
    c.release()
    if ok:
        break
    time.sleep(3)
if not ok:
    sys.exit("No webcam. Allow Terminal in System Settings > Privacy & Security > Camera, then try again.")


def capture(source, *a):
    if source != "mac":
        return real(source, *a)
    v = real(0)
    v.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    v.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return v


cv2.VideoCapture = capture
server = app.ThreadingHTTPServer
app.ThreadingHTTPServer = lambda addr, handler: server(("127.0.0.1", addr[1]), handler)
sys.argv = ["app.py", "--source", "mac"]
app.main()
