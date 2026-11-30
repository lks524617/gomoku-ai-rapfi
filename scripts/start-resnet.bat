@echo off
setlocal
cd /d "%~dp0.."
title ResNet18 Distill Service

set "PY=%PYTHON%"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY set "PY=%%P"
if not defined PY (
  echo   [ERROR] Python 3 not found. Install Python 3.10+ or set PYTHON.
  pause
  exit /b 1
)

echo   Starting ResNet18 distillation service on 127.0.0.1:18767
"%PY%" "%CD%\server\resnet18_distill.py"
pause
