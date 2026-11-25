#!/usr/bin/env bash
set -eu
work=/tmp/corede-critical-8769
if [[ ${1:-} == probe ]]; then
  shift
  UV_CACHE_DIR=/tmp/corede-ui-uv PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -u "$@"
  exit
fi
export UV_CACHE_DIR=/tmp/corede-ui-uv PYTHONDONTWRITEBYTECODE=1
uv run --no-sync corede ui --host 127.0.0.1 --port 8769 > "$work/server.log" 2>&1 &
server=$!
/opt/brave-bin/brave --headless --no-sandbox --disable-gpu --disable-dev-shm-usage --disable-background-networking --disable-crash-reporter --no-first-run --remote-debugging-port=8770 --user-data-dir="$work/profile" about:blank > "$work/browser.log" 2>&1 &
browser=$!
trap 'kill "$browser" "$server" 2>/dev/null || true' EXIT
for attempt in {1..25}; do
  if curl -fsS http://127.0.0.1:8769/ -o /dev/null && curl -fsS http://127.0.0.1:8770/json/list -o /dev/null; then
    break
  fi
  sleep 0.25
done
uv run --no-sync python -u "$work/probe.py"
while kill -0 "$browser" "$server" 2>/dev/null; do sleep 2; done
