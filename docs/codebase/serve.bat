@echo off
REM Serve the code map at http://localhost:8010
REM Stop it with Ctrl+C. Port 8010 so it does not clash with Streamlit (8501).

cd /d "%~dp0"

echo.
echo   Code map  ->  http://localhost:8010/
echo   Ctrl+C to stop.
echo.

timeout /t 1 /nobreak >nul
start "" http://localhost:8010/
py -m http.server 8010
