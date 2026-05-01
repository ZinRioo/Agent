@echo off
REM Switch to DeepSeek V4 (sets env vars only, does not launch claude)
set ANTHROPIC_API_KEY=sk-06f512a36d4947fbbf21b22f001e527d
set ANTHROPIC_AUTH_TOKEN=sk-06f512a36d4947fbbf21b22f001e527d
set ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
set ANTHROPIC_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-v4-pro[1m]
set ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4-flash
set CLAUDE_CODE_SUBAGENT_MODEL=deepseek-v4-flash
set CLAUDE_CODE_EFFORT_LEVEL=max
echo [OK] Switched to DeepSeek V4. Run claude to start.
