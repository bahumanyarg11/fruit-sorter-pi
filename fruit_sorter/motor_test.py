#!/usr/bin/env python3
"""Free-spin motor test (ONLY with the paddle/printed parts detached).

Spins right, brakes, spins left, brakes. Prints the pin levels while driving
so a wiring problem can be told apart from a software one.

    python3 motor_test.py              # 1.5 s each way at 70 %
    python3 motor_test.py --duty 1.0 --secs 2
"""
import argparse
import subprocess
import time

import lgpio

IN1, IN2, ENA = 17, 27, 12
PWM_HZ = 1000


def find_header_chip():
    for n in range(32):
        try:
            h = lgpio.gpiochip_open(n)
        except Exception:  # noqa: BLE001
            continue
        label = lgpio.gpio_get_chip_info(h)[2:]
        if "pinctrl-rp1" in str(label):
            return h
        lgpio.gpiochip_close(h)
    raise SystemExit("header gpiochip (pinctrl-rp1) not found")


def pins():
    out = subprocess.run(["pinctrl", "get", "12,17,27"], capture_output=True, text=True).stdout
    return " | ".join(line.split("//")[0].strip() for line in out.strip().splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duty", type=float, default=0.7)
    ap.add_argument("--secs", type=float, default=1.5)
    a = ap.parse_args()
    duty = min(max(a.duty, 0.0), 1.0)

    h = find_header_chip()
    for p in (IN1, IN2, ENA):
        lgpio.gpio_claim_output(h, p, 0)

    def brake():
        lgpio.gpio_write(h, IN1, 0)
        lgpio.gpio_write(h, IN2, 0)
        lgpio.tx_pwm(h, ENA, PWM_HZ, 0)
        time.sleep(0.01)
        lgpio.gpio_write(h, ENA, 1)

    def spin(right, label):
        lgpio.gpio_write(h, IN1, 1 if right else 0)
        lgpio.gpio_write(h, IN2, 0 if right else 1)
        if duty >= 0.999:
            lgpio.gpio_write(h, ENA, 1)
        else:
            lgpio.tx_pwm(h, ENA, PWM_HZ, duty * 100)
        print(f"{time.strftime('%H:%M:%S')} spinning {label} at {duty:.0%} for {a.secs}s", flush=True)
        time.sleep(0.2)
        print("   pins while driving:", pins(), flush=True)
        time.sleep(max(a.secs - 0.2, 0))

    try:
        spin(True, "RIGHT")
        brake(); print("   brake"); time.sleep(1.0)
        spin(False, "LEFT")
    finally:
        brake()
        print(f"{time.strftime('%H:%M:%S')} done, braked:", pins())
        lgpio.gpiochip_close(h)


if __name__ == "__main__":
    main()
