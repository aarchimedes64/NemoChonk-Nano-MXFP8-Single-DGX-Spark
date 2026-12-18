#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"
ensure_env

cid="$(container_id)"
if [[ -z "$cid" ]]; then
  echo 'vLLM is not running. Nothing to stop.'
  exit 0
fi

echo 'Stopping vLLM. A graceful stop can take up to 120 seconds while a request drains.'
compose stop vllm
echo 'Stopped. Caches are preserved. Run ./start.sh to resume.'
