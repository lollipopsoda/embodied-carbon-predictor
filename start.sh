#!/bin/bash
echo "Installing dependencies (first time may require internet)..."
pip3 install -r requirements.txt
echo "Starting server, browser will open automatically..."
sleep 1
open http://127.0.0.1:8000   # macOS
# xdg-open http://127.0.0.1:8000   # Linux (可替换上行的 open)
python3 app.py