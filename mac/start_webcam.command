#!/bin/bash
# Fruit Finder with the Mac webcam. Keeps running when this window is closed; stop it with stop_webcam.command.
cd "$(dirname "$0")" || exit 1
U=http://localhost:8001; LOG=/tmp/fruit_webcam.log
if curl -s -m 2 $U -o /dev/null; then open $U; echo "Already running."; exit; fi
nohup python3 -u "$PWD/webcam.py" >$LOG 2>&1 </dev/null &
P=$!
disown
echo "Starting the webcam. If macOS asks, allow the camera."
for i in $(seq 190); do
  curl -s -m 2 $U -o /dev/null && { open $U; echo "Running. You can close this window."; exit; }
  kill -0 $P 2>/dev/null || break
  sleep 1
done
echo "It did not start:"; tail -5 $LOG
