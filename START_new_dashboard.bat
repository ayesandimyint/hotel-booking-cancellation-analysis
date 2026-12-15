@echo off
title NEW dashboard - Cancellation Pattern (port 8501)
cd /d "%~dp0dashboard"
echo Starting NEW dashboard at http://localhost:8501 ... keep this window open.
start "" cmd /c "timeout /t 10 >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501 --server.headless true
pause
