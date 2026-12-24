#!/bin/bash
# Start (or restart) the fruit classification demo dashboard on port 8000.
cd "$(dirname "$0")"
pkill -f "^venv/bin/python fruit_" 2>/dev/null
sleep 0.5
nohup setsid venv/bin/python fruit_demo.py "$@" > demo.log 2>&1 < /dev/null &
echo "demo dashboard starting: http://$(hostname -I | awk '{print $1}'):8000  (log: demo.log)"
