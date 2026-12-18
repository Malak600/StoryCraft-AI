@echo off
REM Double-click to start StoryCraft (Windows). First run installs what it needs.
cd /d "%~dp0"
if not exist .venv (python -m venv .venv)
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
echo.
echo StoryCraft opens in its own window in a few seconds (http://127.0.0.1:8000). Press Ctrl+C here to stop.
start "" /b python open_app.py
python -m uvicorn main:app --port 8000
pause
