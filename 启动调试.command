#!/bin/zsh
set -eu
umask 077
cd "${0:A:h}"
export HARNESS_HOST=127.0.0.1 HARNESS_DB=.harness/retail.sqlite
unset REDIS_URL
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
python=.venv/bin/python
if ! "$python" -c 'import langgraph.graph, fastapi, uvicorn, openai, dotenv, mcp' 2>/dev/null; then
  "$python" -m pip install -r requirements.lock
fi
"$python" -m harness.setup
echo 'Echo-Agent · 离线模拟 · 按 Control+C 停止。在线咨询请单独使用 --live。'
exec "$python" -u -m harness --offline --local-test
