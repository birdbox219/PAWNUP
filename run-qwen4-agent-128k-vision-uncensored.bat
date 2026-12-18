@echo off
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-qwen4.ps1" -Profile agent-128k -Uncensored -Vision %*
