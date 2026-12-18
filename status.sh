#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
ensure_env

compose ps --all

cid="$(container_id)"
if [[ -z "$cid" ]]; then
  echo 'No vLLM container yet. Run ./start.sh first.'
  exit 0
fi

port="$(env_value PORT 8888)"
bind="$(env_value BIND 0.0.0.0)"
host="$bind"
[[ "$host" == 0.0.0.0 ]] && host=127.0.0.1
[[ "$host" == :: ]] && host='[::1]'
if [[ "$host" == *:* && "$host" != \[* ]]; then
  host="[$host]"
fi

if command -v curl >/dev/null 2>&1 && curl --fail --silent --show-error --max-time 2 "http://${host}:${port}/health" >/dev/null; then
  echo "Health: ready at http://${host}:${port}/health"
else
  echo "Health: not ready yet. Follow ./logs.sh if startup is still running."
fi

echo 'Recent logs:'
compose logs --tail 20 --timestamps vllm
