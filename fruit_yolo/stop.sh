#!/bin/bash
# Stop Fruit Finder only.
pkill -f "fruit_yolo/app.py" && echo "Stopped" || echo "Was not running"
