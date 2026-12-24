#!/bin/bash
# Run on the Pi, once: copies the programs to ~/fruit_sorter and ~/fruit_yolo and installs the Python packages.
# An existing ~/fruit_sorter is never overwritten. Nothing here moves the motor.
set -e
cd "$(dirname "$0")"
if [ -d ~/fruit_sorter/models ]; then echo "~/fruit_sorter already exists: left as it is"
else mkdir -p ~/fruit_sorter && cp -R fruit_sorter/. ~/fruit_sorter/; fi
mkdir -p ~/fruit_yolo && cp -R fruit_yolo/. ~/fruit_yolo/
[ -x ~/fruit_sorter/venv/bin/python ] || python3 -m venv ~/fruit_sorter/venv
~/fruit_sorter/venv/bin/python -c "import numpy, cv2, onnxruntime" 2>/dev/null || ~/fruit_sorter/venv/bin/python -m pip install -r requirements.txt
echo "Installed. Start it with: ~/fruit_yolo/start.sh"
