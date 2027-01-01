@echo off
chcp 65001 >nul
title Generador de mapas
setlocal
cd /d "%~dp0"
set "runtime=python"
if exist ".venv\Scripts\python.exe" set "runtime=.venv\Scripts\python.exe"
"%runtime%" -m mapgen interfaz --idioma es
if errorlevel 1 (
  echo Si falta Python o alguna dependencia, ejecuta "Instalar.bat".
  pause
  exit /b 1
)
exit /b 0
