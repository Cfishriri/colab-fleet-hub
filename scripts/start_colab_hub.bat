@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0start_colab_hub.ps1"
if errorlevel 1 pause
