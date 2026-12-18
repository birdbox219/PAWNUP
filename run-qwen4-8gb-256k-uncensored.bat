@echo off
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-qwen4.ps1" -Profile deep-256k -Uncensored -FullVram %*
