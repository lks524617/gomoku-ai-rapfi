@echo off
setlocal
cd /d "%~dp0.."
title Fetch official pytorch-nnue-trainer

if exist "third_party\pytorch-nnue-trainer\train.py" (
  echo   Official trainer already present. Nothing to do.
  pause
  exit /b 0
)
where git >nul 2>&1
if errorlevel 1 (
  echo   [ERROR] git not found in PATH.
  pause
  exit /b 1
)

echo   Cloning https://github.com/dhbloo/pytorch-nnue-trainer.git
git clone --depth 1 https://github.com/dhbloo/pytorch-nnue-trainer.git "third_party\pytorch-nnue-trainer"
if errorlevel 1 (
  echo   [ERROR] clone failed. Check network or set RAPFI_TRAINER_DIR manually.
) else (
  echo   Done. Install dependencies with:
  echo     python -m pip install -r requirements.txt
  echo     python -m pip install .
)
pause
