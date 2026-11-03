@echo off
title BridgeAI - Python FastAPI Backend Server
echo Starting BridgeAI Python Backend on http://localhost:8000...
cd /d "%~dp0"
python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
pause

