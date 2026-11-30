@echo off
setlocal
cd /d "%~dp0.."
title Gomoku AI + Rapfi Bridge

echo.
echo   ================================================
echo    Gomoku AI Analyzer + Rapfi Native Engine
echo   ================================================
echo.

set "PY=%PYTHON%"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY set "PY=%%P"
if not defined PY (
  echo   [ERROR] Python 3 not found. Install Python 3.10+ or set PYTHON.
  pause
  exit /b 1
)
echo   Python : %PY%

if not exist "third_party\rapfi-native" (
  echo   [WARN] Rapfi engine dir not found.
  echo          Put rapfi-native under third_party\ or set RAPFI_ENGINE_DIR.
)
if not exist "third_party\pytorch-nnue-trainer\train.py" (
  echo   [WARN] Official trainer not found. Run scripts\setup-upstream.bat first.
)
echo.
echo   Keep this window open. Close it to stop the bridge.
echo.

if exist "server\resnet18_distill.py" (
  start "ResNet18 Distill" /min "%PY%" "%CD%\server\resnet18_distill.py"
  echo   ResNet18 service  : 127.0.0.1:18767
)
if exist "server\rapfi_official_trainer.py" (
  start "Rapfi Official Trainer" /min "%PY%" "%CD%\server\rapfi_official_trainer.py"
  echo   Official trainer  : 127.0.0.1:18768
)
echo   Bridge + Web UI     : 127.0.0.1:18766
echo.

"%PY%" "%CD%\server\rapfi_bridge.py"
echo.
echo   Bridge stopped (exit code %ERRORLEVEL%).
pause
