#!/bin/bash
# Start Fruit Finder on port 8001. Does not change or restart the first dashboard. Never moves the motor.
cd ~/fruit_yolo || exit 1
up() { curl -s -o /dev/null -m 3 http://127.0.0.1:8001/history; }
IP=$(hostname -I | cut -d' ' -f1)
if up; then echo "Already running: http://$IP:8001"; exit 0; fi
nohup setsid ~/fruit_sorter/venv/bin/python ~/fruit_yolo/app.py "$@" >app.log 2>&1 </dev/null &
for _ in $(seq 40); do up && { echo "READY: http://$IP:8001"; exit 0; }; sleep 0.5; done
echo "ERROR: did not start"; tail -5 app.log; exit 1
