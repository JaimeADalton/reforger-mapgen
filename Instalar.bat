@echo off
chcp 65001 >nul
title Instalar el generador de mapas
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (echo. & echo No se ha podido instalar. Comprueba que Python 3.12 esta instalado.) else (echo. & echo Listo. Ya puedes abrir "Generador de mapas.bat".)
pause
