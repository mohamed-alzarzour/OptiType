@echo off
REM ──────────────────────────────────────────────
REM Build OptiType — Eye-Based Typing System (Windows)
REM ──────────────────────────────────────────────

echo === OptiType — Windows Build ===
echo.

REM 1. Install dependencies
echo [1/4] Installing dependencies...
pip install -r requirements.txt
pip install pyinstaller

REM 2. Clean old builds
echo [2/4] Cleaning old builds...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

REM 3. Build with PyInstaller
echo [3/4] Building application...
pyinstaller build.spec

echo.
echo === Build complete! ===
echo   Run:      dist\OptiType\OptiType.exe
echo   Installer: Open installer.iss with Inno Setup and compile
echo.
pause
