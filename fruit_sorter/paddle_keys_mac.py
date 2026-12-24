#!/usr/bin/env python3
"""Step the sorter paddle from the Mac keyboard (one small step per press).
  <- / ->  one step left / right        down arrow  back to centre
  h        set the current position as centre       space  stop
  + / -    longer / shorter step        ] / [  allow more / fewer steps each side
  q        quit
  python3 paddle_keys_mac.py                 (Pi at raspberrypi.local)
  python3 paddle_keys_mac.py --pi 10.0.0.5
"""
import argparse
import json
import sys
import termios
import tty
import urllib.request


def post(base, path):
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base}/{path}", method="POST"), timeout=10) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"msg": f"error: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", default="raspberrypi.local")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    base = f"http://{a.pi}:{a.port}"
    st = json.load(urllib.request.urlopen(f"{base}/status", timeout=5))
    print(__doc__.split("\n  python3")[0])
    print(f"connected to {base}: position {st['position']:+d}, step {st['step_ms']} ms at "
          f"{st['step_duty'] * 100:.0f}% power, limit +-{st['max_steps']} steps\n")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            c = sys.stdin.read(1)
            if c == "q":
                break
            cmd = None
            if c == "\x1b" and sys.stdin.read(1) == "[":
                cmd = {"D": "left", "C": "right", "B": "center"}.get(sys.stdin.read(1))
            elif c == " ":
                cmd = "stop"
            elif c == "h":
                cmd = "zero"
            elif c in "+=-_":
                st = json.load(urllib.request.urlopen(f"{base}/status", timeout=5))
                cmd = f"set?step_ms={st['step_ms'] + (5 if c in '+=' else -5)}"
            elif c in "[]":
                st = json.load(urllib.request.urlopen(f"{base}/status", timeout=5))
                cmd = f"set?max_steps={st['max_steps'] + (1 if c == ']' else -1)}"
            if cmd:
                print("  " + post(base, cmd)["msg"], flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        post(base, "stop")


if __name__ == "__main__":
    main()
