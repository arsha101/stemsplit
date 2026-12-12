@echo off
rem Double-click this file to start the stemsplit web page (Windows).
rem It opens your browser automatically. Keep this window open while you use it.
title stemsplit - keep this window open
cd /d "%~dp0"

if exist ".venv\Scripts\stemsplit-ui.exe" (
    ".venv\Scripts\stemsplit-ui.exe" %*
) else (
    where stemsplit-ui >nul 2>nul
    if errorlevel 1 (
        echo stemsplit is not installed yet. In this folder run:
        echo     python -m venv .venv
        echo     .venv\Scripts\python -m pip install ".[ui]"
    ) else (
        stemsplit-ui %*
    )
)

echo.
echo stemsplit has stopped. You can close this window.
pause
