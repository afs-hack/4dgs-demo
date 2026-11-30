@echo off
rem start_demo.bat - double-click to run the flipbook demo.
rem Starts a local web server in this folder and opens the player in Chrome.
rem Close the "splat server" window to stop it.

cd /d "%~dp0"
start "splat server" python -m http.server 8000
timeout /t 2 /nobreak >nul
start chrome http://localhost:8000
