@echo off
title AutoApply Local Server
cd /d "%~dp0"
start "" cmd /c "timeout /t 3 >nul && start http://127.0.0.1:8000"
echo Starting AutoApply Local at http://127.0.0.1:8000 ...
echo Keep this black window open while applying to jobs. Close it when finished.
python -m uvicorn app:app --host 127.0.0.1 --port 8000
pause