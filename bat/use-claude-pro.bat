@echo off
REM ============================================================
REM  Claude Code Pro launch script
REM  Only affects this window, does not modify system env vars
REM ============================================================

REM -- Proxy settings --
set http_proxy=http://127.0.0.1:7890
set https_proxy=http://127.0.0.1:7890

echo [INFO] Launching Claude Code (Pro)...
claude
