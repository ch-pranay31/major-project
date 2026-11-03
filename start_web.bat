@echo off
title BridgeAI - Node.js Web Server
echo Starting BridgeAI Web Interface on http://localhost:3000...
cd /d "%~dp0web"
node server.js
pause

