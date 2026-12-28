@echo off
chcp 65001 >nul
title Generador de mapas
cd /d "%~dp0"
python -m mapgen interfaz
if errorlevel 1 pause
