@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python이 설치되어 있지 않습니다. python.org 에서 설치 후 Add to PATH를 체크하세요.
  pause
  exit /b 1
)
python -c "import numpy, torch, pygame" >nul 2>nul
if errorlevel 1 (
  pip install numpy torch pygame
)
python X.py
pause
