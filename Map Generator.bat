@echo off
chcp 65001 >nul
title Map Generator
setlocal
cd /d "%~dp0"
set "runtime=python"
if exist ".venv\Scripts\python.exe" set "runtime=.venv\Scripts\python.exe"
"%runtime%" -m mapgen ui --lang en
if errorlevel 1 (
  echo If Python or a required package is missing, run "Install.bat".
  pause
  exit /b 1
)
exit /b 0
