#!/usr/bin/env python3
"""Fruit sorter paddle on a Raspberry Pi 5: 12 V Johnson geared DC motor through an L298N.

Wiring (BCM):  IN1 = GPIO17 (pin 11), IN2 = GPIO27 (pin 13), ENA = GPIO12 (pin 32), L298N GND to Pi GND.

SAFETY - the paddle may only swing ~20-30 deg each side of centre, between printed stops:
  * every key press = ONE short, low-power pulse (a small step), then the motor is braked
  * a step counter keeps the paddle inside +-max_steps from centre; presses past the limit are refused
  * hard caps that no setting can exceed: duty <= 50 %, pulse <= 80 ms, max_steps <= 20
  * one step at a time: presses that arrive while a step is running are ignored (no queue / runaway)
  * idle state = motor braked (L298N: ENA high, IN1 = IN2 = low), so the motor never keeps pushing
The counter assumes the paddle is CENTRED when the server starts. If not, centre it by hand
and send "zero" (key h).

Calibrate once: centre the paddle, press -> until it is a few degrees short of the stop.
That number of presses is max_steps (key ] / [ adjusts it). Settings are saved in paddle_config.json.

Control: HTTP on port 8765 - browser page at http://<pi>:8765 (arrow keys), the Mac script
paddle_keys_mac.py, or POST /left /right /center /zero /stop, POST /set?step_ms=30, GET /status.
From Python later (the classifier):  from paddle_pi import Paddle; p = Paddle(); p.step(-1); p.center()
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import lgpio

IN1, IN2, ENA = 17, 27, 12
PWM_HZ = 1000                 # the L298N switches slowly: ~1 kHz
CAP_DUTY, CAP_MS, CAP_STEPS = 0.50, 80, 60
CAP_ROT_MS, CAP_DEG = 600, 90     # timed rotation: longest single pulse, widest allowed angle
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paddle_config.json")
DEFAULTS = {"step_duty": 0.35, "step_ms": 25, "max_steps": 5, "gap_ms": 150, "swap": False,
            "rpm": 30, "rot_duty": 1.0, "max_deg": 50, "lag_ms": 0}


def find_header_chip():
    """Pi 5 header GPIOs live on the RP1 chip; its number differs between kernels (4 or 15...)."""
    for c in range(0, 32):
        try:
            h = lgpio.gpiochip_open(c)
        except Exception:  # noqa: BLE001
            continue
        label = lgpio.gpio_get_chip_info(h)[2:]
        lgpio.gpiochip_close(h)
        if "pinctrl-rp1" in str(label):
            return c
    raise RuntimeError("RP1 GPIO chip not found")


class Paddle:
    def __init__(self, **over):
        self.cfg = dict(DEFAULTS)
        if os.path.exists(CONFIG):
            self.cfg.update(json.load(open(CONFIG)))
        self.cfg.update({k: v for k, v in over.items() if v is not None})
        self._clamp()
        self.h = lgpio.gpiochip_open(find_header_chip())
        for p in (IN1, IN2, ENA):
            lgpio.gpio_claim_output(self.h, p, 0)
        self._pwm_on = False
        self.pos = 0                  # steps from centre: negative = left, positive = right
        self.angle = 0.0              # estimated degrees from centre from timed rotations
        self.busy = False
        self._lock = threading.Lock()
        self._stop = False
        self.brake()

    # ---- low level ----
    def _clamp(self):
        c = self.cfg
        c["step_duty"] = min(max(float(c["step_duty"]), 0.05), CAP_DUTY)
        c["step_ms"] = int(min(max(int(c["step_ms"]), 5), CAP_MS))
        c["max_steps"] = int(min(max(int(c["max_steps"]), 1), CAP_STEPS))
        c["gap_ms"] = int(max(int(c["gap_ms"]), 80))
        c["rpm"] = min(max(float(c["rpm"]), 1.0), 500.0)
        c["rot_duty"] = min(max(float(c["rot_duty"]), 0.1), 1.0)
        c["max_deg"] = min(max(float(c["max_deg"]), 1.0), CAP_DEG)
        c["lag_ms"] = min(max(float(c["lag_ms"]), 0.0), 200.0)

    def brake(self):
        lgpio.gpio_write(self.h, IN1, 0)
        lgpio.gpio_write(self.h, IN2, 0)
        if self._pwm_on:
            try:
                lgpio.tx_pwm(self.h, ENA, 0, 0)       # cancel PWM
            except lgpio.error:
                lgpio.tx_pwm(self.h, ENA, PWM_HZ, 0)
            self._pwm_on = False
        lgpio.gpio_write(self.h, ENA, 1)          # ENA high + IN1 = IN2 = low -> L298N brakes the motor

    def _pulse(self, direction, duty=None, ms=None):
        duty = self.cfg["step_duty"] if duty is None else duty
        ms = self.cfg["step_ms"] if ms is None else ms
        right = (direction > 0) != bool(self.cfg["swap"])
        lgpio.gpio_write(self.h, ENA, 0)
        lgpio.gpio_write(self.h, IN1, 1 if right else 0)
        lgpio.gpio_write(self.h, IN2, 0 if right else 1)
        try:
            self._pwm_on = True
            if duty >= 0.999:
                lgpio.gpio_write(self.h, ENA, 1)      # full power, no PWM
                self._pwm_on = False
            else:
                lgpio.tx_pwm(self.h, ENA, PWM_HZ, duty * 100)
            time.sleep(ms / 1000)
        finally:
            self.brake()                              # always stop, even if something above fails

    # ---- moves ----
    def step(self, direction):
        """One small step left (-1) or right (+1). Returns a message; refuses beyond the limit."""
        direction = 1 if direction > 0 else -1
        with self._lock:
            if self.busy:
                return "busy (previous step still running)"
            if abs(self.pos + direction) > self.cfg["max_steps"]:
                return f"limit reached ({'left' if direction < 0 else 'right'} {self.cfg['max_steps']} steps) - not moving"
            self.busy = True
        try:
            self._pulse(direction)
            self.pos += direction
            time.sleep(self.cfg["gap_ms"] / 1000)
        finally:
            self.busy = False
        return f"step {'left' if direction < 0 else 'right'} -> position {self.pos:+d}/{self.cfg['max_steps']}"

    def ms_for(self, deg):
        """Pulse time for `deg` degrees: start-up lag + deg / (rpm * 6 deg/s).
        rpm = effective speed on this supply/driver, lag_ms = time lost getting up to speed."""
        return self.cfg["lag_ms"] + deg / (self.cfg["rpm"] * 6.0) * 1000.0

    def rotate(self, direction, deg):
        """Timed rotation by `deg` degrees (open loop, from the motor's rpm). Refuses past max_deg."""
        direction = 1 if direction > 0 else -1
        deg = abs(float(deg))
        ms = self.ms_for(deg)
        if ms > CAP_ROT_MS:
            return f"refused: {deg:g} deg needs {ms:.0f} ms, over the {CAP_ROT_MS} ms cap"
        with self._lock:
            if self.busy:
                return "busy (previous move still running)"
            if abs(self.angle + direction * deg) > self.cfg["max_deg"] + 1e-6:
                return f"limit: {self.angle:+.0f} deg now, max {self.cfg['max_deg']:g} deg - not moving"
            self.busy = True
        try:
            self._pulse(direction, self.cfg["rot_duty"], ms)
            self.angle += direction * deg
            time.sleep(self.cfg["gap_ms"] / 1000)
        finally:
            self.busy = False
        return f"rotated {'left' if direction < 0 else 'right'} {deg:g} deg in {ms:.0f} ms -> angle {self.angle:+.0f}"

    def center(self):
        self._stop = False
        if abs(self.angle) > 1e-6:
            self.rotate(-1 if self.angle > 0 else 1, abs(self.angle))
        while self.pos != 0 and not self._stop:
            msg = self.step(-1 if self.pos > 0 else 1)
            if msg.startswith("busy"):
                time.sleep(0.05)
        return f"centred (position {self.pos:+d})"

    def zero(self):
        self.pos = 0
        self.angle = 0.0
        return "this position is now centre (0)"

    def stop(self):
        self._stop = True
        self.brake()
        return "stopped"

    def set(self, **kw):
        for k in ("step_duty", "step_ms", "max_steps", "gap_ms", "rpm", "rot_duty", "max_deg", "lag_ms"):
            if k in kw:
                self.cfg[k] = kw[k]
        if "swap" in kw:
            self.cfg["swap"] = str(kw["swap"]).lower() in ("1", "true", "yes")
        self._clamp()
        json.dump(self.cfg, open(CONFIG, "w"), indent=2)
        return "settings: " + ", ".join(f"{k}={v}" for k, v in self.cfg.items())

    def status(self):
        return {"position": self.pos, "angle": round(self.angle, 1), "busy": self.busy, **self.cfg}

    def close(self):
        self.brake()
        for p in (IN1, IN2, ENA):
            lgpio.gpio_write(self.h, p, 0)
        lgpio.gpiochip_close(self.h)


PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Paddle</title><style>body{font:16px system-ui;text-align:center;margin-top:10vh;background:#f4f2ee}
button{font-size:24px;padding:20px 34px;margin:8px;border-radius:14px;border:0;background:#1d2a44;color:#fff}
.s{background:#666;font-size:16px;padding:12px 18px}#stop{background:#a33}#m{color:#333;margin-top:22px}</style>
<h2>Fruit sorter paddle</h2>
<button onclick="go('left')">&larr; step</button><button onclick="go('center')">centre</button>
<button onclick="go('right')">step &rarr;</button><br>
<button class=s id=stop onclick="go('stop')">stop</button><button class=s onclick="go('zero')">set centre here</button>
<p id=m>&larr; / &rarr; = one small step &nbsp; &darr; = back to centre &nbsp; h = set centre here</p>
<script>
async function go(c){const r=await fetch('/'+c,{method:'POST'});const j=await r.json();
 document.getElementById('m').textContent=j.msg}
addEventListener('keydown',e=>{if(e.repeat)return;const k={ArrowLeft:'left',ArrowRight:'right',ArrowDown:'center',h:'zero',' ':'stop'}[e.key];
 if(k){e.preventDefault();go(k)}});
</script>"""


def serve(paddle, port):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json"):
            b = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/status"):
                return self._send(200, paddle.status())
            self._send(200, PAGE, "text/html")

        def do_POST(self):
            u = urlparse(self.path)
            cmd = u.path.strip("/")
            if cmd == "left":
                msg = paddle.step(-1)
            elif cmd == "right":
                msg = paddle.step(1)
            elif cmd == "center":
                msg = paddle.center()
            elif cmd == "zero":
                msg = paddle.zero()
            elif cmd == "stop":
                msg = paddle.stop()
            elif cmd == "rotate":
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                try:
                    msg = paddle.rotate(1 if q.get("dir", "right") == "right" else -1, float(q.get("deg", 5)))
                except ValueError:
                    msg = "bad deg"
            elif cmd == "set":
                msg = paddle.set(**{k: v[0] for k, v in parse_qs(u.query).items()})
            else:
                return self._send(404, {"msg": "use /left /right /center /zero /stop /set"})
            print(time.strftime("%H:%M:%S"), cmd, "->", msg, flush=True)
            self._send(200, {"msg": msg, **paddle.status()})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    print(f"paddle server on port {port}: {paddle.status()}", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--step-duty", type=float, help=f"power per step, 0..{CAP_DUTY}")
    ap.add_argument("--step-ms", type=int, help=f"pulse length per step, ms (<= {CAP_MS})")
    ap.add_argument("--max-steps", type=int, help="steps allowed each side of centre")
    a = ap.parse_args()
    p = Paddle(step_duty=a.step_duty, step_ms=a.step_ms, max_steps=a.max_steps)
    try:
        serve(p, a.port)
    finally:
        p.close()


if __name__ == "__main__":
    main()
