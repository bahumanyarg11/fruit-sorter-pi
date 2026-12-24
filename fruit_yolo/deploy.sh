#!/bin/bash
# Copy Fruit Finder from the Mac to the Pi and start it on port 8001. Leaves ~/fruit_sorter alone.
# Usage: ./deploy.sh <pi-address>   (run install.sh on the Pi once first)
cd "$(dirname "$0")" || exit 1
[ -n "$1" ] || { echo "Usage: ./deploy.sh <pi-address>"; exit 1; }
H=pi@$1
O=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=4)
ssh "${O[@]}" "$H" 'mkdir -p ~/fruit_yolo/models; df -h ~ | tail -1' || exit 1
scp -q "${O[@]}" app.py detect.py index.html start.sh stop.sh "$H:fruit_yolo/" & a=$!
scp -q "${O[@]}" models/fruit26n.onnx models/namer.onnx models/names.npz models/states.npz "$H:fruit_yolo/models/" & b=$!
wait $a || exit 1
wait $b || exit 1
ssh "${O[@]}" "$H" 'bash ~/fruit_yolo/stop.sh; bash ~/fruit_yolo/start.sh'
