#!/bin/bash
# (re)start the paddle server in the background; log in ~/fruit_sorter/paddle.log
cd "$(dirname "$0")"
pkill -f "^python3 paddle_pi" 2>/dev/null
sleep 0.5
nohup setsid python3 paddle_pi.py "$@" > paddle.log 2>&1 < /dev/null &
