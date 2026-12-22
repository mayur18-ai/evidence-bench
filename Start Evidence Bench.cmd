@echo off
cd /d "%~dp0"
echo When the server is ready, open http://127.0.0.1:8765 in your browser.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run.py
) else (
  python run.py
)
pause
