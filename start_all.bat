@echo off
title BridgeAI - Unified Launcher
echo ======================================================================
echo           BridgeAI - Structural Defect Intelligence Platform
echo ======================================================================
echo Starting Python Backend (FastAPI on port 8000)...
start "BridgeAI Backend (Port 8000)" cmd /k "%~dp0start_backend.bat"

timeout /t 3 /nobreak >nul

echo Starting Node.js Web Server (Port 3000)...
start "BridgeAI Web UI (Port 3000)" cmd /k "%~dp0start_web.bat"

timeout /t 2 /nobreak >nul

echo Opening BridgeAI in your default browser...
start http://localhost:3000

echo ======================================================================
echo Platform is active!
echo Web UI:      http://localhost:3000
echo Python API:  http://localhost:8000/docs
echo ======================================================================
pause

