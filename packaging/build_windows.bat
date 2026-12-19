@echo off
setlocal
REM ==============================================================================
REM OptiType v8.0 - Windows 10/11 Build Script (.exe Installer + Portable .zip)
REM ==============================================================================
set "VERSION=8.0.0"

cd /d "%~dp0\.."
echo === OptiType v%VERSION% - Windows Build ===
echo.

REM 1. Create / reuse Windows virtual environment (64-bit Python 3.12 recommended)
if exist ".venv_win\Scripts\python.exe" goto :have_venv
echo [1/5] Creating Windows virtual environment .venv_win ...
py -3.12 -m venv .venv_win 2>nul
if not errorlevel 1 goto :have_venv
py -3.11 -m venv .venv_win 2>nul
if not errorlevel 1 goto :have_venv
python -m venv .venv_win
if errorlevel 1 goto :err_python

:have_venv
set "PY=.venv_win\Scripts\python.exe"

echo [2/5] Installing dependencies and PyInstaller...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :err_pip

echo [3/5] Rebuilding ML models natively for Windows Python/scikit-learn...
set "PYTHONPATH=%CD%\src"
"%PY%" -c "from optitype.ml import trainer; df=trainer.assemble_dataset(); res=trainer.train_all_models(df); trainer.save_all_models(res); print('Models rebuilt:', len(res))"
if errorlevel 1 goto :err_models

echo [4/5] Building standalone OptiType.exe with PyInstaller...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist Output rmdir /s /q Output
if not exist packaging\out mkdir packaging\out
if exist "packaging\out\OptiType_%VERSION%_windows_x64.zip" del /q "packaging\out\OptiType_%VERSION%_windows_x64.zip"
if exist "packaging\out\OptiType_Setup_%VERSION%.exe" del /q "packaging\out\OptiType_Setup_%VERSION%.exe"

"%PY%" -m PyInstaller --clean --noconfirm packaging\build.spec
if errorlevel 1 goto :err_pyinstaller

echo [5/5] Creating Portable ZIP and Windows Installer...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\OptiType' -DestinationPath 'packaging\out\OptiType_%VERSION%_windows_x64.zip' -Force"
if errorlevel 1 goto :err_zip

set "ISCC="
if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if exist "C:\Program Files\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"

if not defined ISCC goto :no_inno
echo Compiling modern dark installer with Inno Setup: "%ISCC%"
"%ISCC%" installer.iss
if errorlevel 1 goto :err_inno
if exist "Output\OptiType_Setup_%VERSION%.exe" copy /Y "Output\OptiType_Setup_%VERSION%.exe" "packaging\out\OptiType_Setup_%VERSION%.exe" >nul
goto :done

:no_inno
echo.
echo Note: Inno Setup 6 not found - skipped Setup .exe compilation.
echo Install Inno Setup 6 from https://jrsoftware.org/isdl.php and re-run this script to build OptiType_Setup_%VERSION%.exe

:done
echo.
echo === Windows Build Complete! ===
echo   Portable Folder: dist\OptiType\OptiType.exe
echo   Portable ZIP:    packaging\out\OptiType_%VERSION%_windows_x64.zip
echo   Installer EXE:   packaging\out\OptiType_Setup_%VERSION%.exe
echo.
dir /b packaging\out
pause
exit /b 0

:err_python
echo.
echo ERROR: Python not found. Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/ with "Add python.exe to PATH".
pause
exit /b 1

:err_pip
echo.
echo ERROR: Failed to install Python dependencies.
echo Tip: MediaPipe requires 64-bit Python 3.12 on Windows - not 3.13/3.14 yet.
echo If you used a newer Python version, delete .venv_win, install 64-bit Python 3.12, and run this script again.
pause
exit /b 1

:err_models
echo.
echo ERROR: Failed to rebuild ML models.
pause
exit /b 1

:err_pyinstaller
echo.
echo ERROR: PyInstaller build failed.
pause
exit /b 1

:err_zip
echo.
echo ERROR: Failed to create Portable ZIP archive.
pause
exit /b 1

:err_inno
echo.
echo ERROR: Inno Setup compilation failed.
pause
exit /b 1
