@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "lang=en"
title Install Map Generator
if /I "%~1"=="es" (
  set "lang=es"
  title Instalar el generador de mapas
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 python -m venv .venv
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 goto problem
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problem
".venv\Scripts\python.exe" -c "import mapgen.export, mapgen.interfaz, mapgen.tactico; from mapgen.i18n import catalogue; catalogue()"
if errorlevel 1 goto problem
if "%lang%"=="es" (
  echo Listo. Ya puedes abrir "Generador de mapas.bat".
) else (
  echo Ready. Double-click "Map Generator.bat" to start.
)
pause
exit /b 0

:problem
if "%lang%"=="es" (
  echo No se pudo instalar. Comprueba Python 3.12 y los mensajes anteriores.
) else (
  echo Installation failed. Check that Python 3.12 is installed and read the messages above.
)
pause
exit /b 1
