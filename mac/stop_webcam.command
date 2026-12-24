#!/bin/bash
# Stops the dashboard and turns the webcam off.
pkill -f mac/webcam.py && echo "Stopped." || echo "It was not running."
