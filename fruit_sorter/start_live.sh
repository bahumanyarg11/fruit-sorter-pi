#!/bin/bash
# Start (or restart) the live fruit classification dashboard on port 8000.
cd "$(dirname "$0")"
pkill -f "^venv/bin/python fruit_live" 2>/dev/null
sleep 0.5
nohup setsid venv/bin/python fruit_live.py "$@" > live.log 2>&1 < /dev/null &
echo "live camera dashboard starting: http://$(hostname -I | awk '{print $1}'):8000  (log: live.log)"
