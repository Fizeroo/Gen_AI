@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create and install the environment using the README first.
    exit /b 1
)
set "HOST=127.0.0.1"
set "PORT=%~1"
if not defined PORT set "PORT=8518"
if /i "%~2"=="lan" set "HOST=0.0.0.0"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address "%HOST%" --server.port "%PORT%" --server.headless true
if errorlevel 1 (
    echo Startup failed. If the port is in use, try start.cmd 8519.
    exit /b 1
)
