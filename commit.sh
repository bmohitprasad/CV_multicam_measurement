#!/bin/bash
# usage: ./commit.sh "message"
git add -A && git commit -q -F - <<MSG
$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Ap23pLQPwopHfcBM31BQhc
MSG
git log --oneline -1
