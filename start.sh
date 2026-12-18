#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/common.sh"

case "${1:-}" in
  '') mode=start ;;
  --no-launch) mode=validate ;;
  --pull) mode=pull ;;
  *) echo 'Usage: ./start.sh [--no-launch | --pull]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Too many arguments.' >&2; exit 2; }

ensure_env
compose config --quiet
if [[ "$mode" == validate ]]; then
  echo 'Compose configuration is valid. No image built or started. Secrets are hidden.'
  echo 'Launch command: docker compose up --detach vllm (from this repository).'
  exit 0
fi

[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || {
  echo 'Run this recipe on the Linux/aarch64 DGX Spark. Use --no-launch for local configuration validation.' >&2
  exit 1
}
docker info >/dev/null

if [[ "$(env_value INSTALL_MODE source)" == precompiled ]]; then
  echo 'INSTALL_MODE=precompiled is not a GB10 build. Set INSTALL_MODE=source in .env for this Spark recipe.' >&2
fi

image="$(env_value IMAGE nemochonk-nano-spark:preview)"
if [[ "$mode" == pull ]]; then
  echo 'Rebuilding the GB10 image and pulling fresh base layers. This can take a long time.'
  compose build --pull vllm
elif [[ "$image" == nemochonk-nano-spark:preview ]]; then
  echo 'Building the GB10 image if needed. The first source build can take a long time.'
  compose build vllm
elif ! docker image inspect "$image" >/dev/null 2>&1; then
  echo 'Building the local image. The first build can take a long time.'
  compose build vllm
fi

echo 'Starting vLLM in the background.'
compose up --detach vllm
port="$(env_value PORT 8888)"
echo 'vLLM is starting in the background. You can disconnect SSH now.'
echo 'First run downloads the model and compiles kernels; later starts reuse the caches.'
echo "Follow startup with ./logs.sh and readiness with ./status.sh."
echo "Health check: curl --fail http://127.0.0.1:${port}/health"
