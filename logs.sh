#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
ensure_env

cid="$(container_id)"
if [[ -z "$cid" ]]; then
  echo 'No vLLM container yet. Run ./start.sh first, then ./logs.sh.' >&2
  exit 1
fi

echo 'Following vLLM logs. Ctrl-C only exits the viewer; the server keeps running.'
compose logs --follow --tail 100 --timestamps vllm
