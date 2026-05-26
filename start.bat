@echo off
title Embodied Carbon Predictor
echo 正在安装依赖（首次需要联网）...
pip install -r requirements.txt
echo 启动服务，浏览器将自动打开...
start http://127.0.0.1:8000
python app.py
pause