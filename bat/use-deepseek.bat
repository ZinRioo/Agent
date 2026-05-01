@echo off
REM ============================================================
REM  Temporarily switch to DeepSeek API and launch Claude Code
REM  Only affects this window, does not modify system env vars
REM ============================================================

REM -- Proxy settings --
set http_proxy=http://127.0.0.1:7890
set https_proxy=http://127.0.0.1:7890

REM -- DeepSeek API Key --
set ANTHROPIC_API_KEY=sk-06f512a36d4947fbbf21b22f001e527d
set ANTHROPIC_AUTH_TOKEN=sk-06f512a36d4947fbbf21b22f001e527d

REM -- DeepSeek Anthropic-compatible endpoint --
set ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic

REM -- Model mapping: all pointing to DeepSeek V4 --
set ANTHROPIC_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4-flash
set CLAUDE_CODE_SUBAGENT_MODEL=deepseek-v4-flash

REM -- Performance settings --
set CLAUDE_CODE_EFFORT_LEVEL=max

REM -- Launch Claude Code --
echo [INFO] DeepSeek API Key set for this session
echo [INFO] Launching Claude Code...
claude
