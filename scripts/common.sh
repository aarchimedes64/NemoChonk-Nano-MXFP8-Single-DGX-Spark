#!/usr/bin/env bash
set -euo pipefail
RECIPE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

command -v docker >/dev/null 2>&1 || { echo 'Install Docker Engine and Docker Compose v2.30+ first.' >&2; exit 1; }
docker compose version >/dev/null

ensure_env() {
  if [[ ! -f "$RECIPE_DIR/.env" ]]; then
    (umask 077; cp "$RECIPE_DIR/.env.sample" "$RECIPE_DIR/.env")
    echo 'Created .env from .env.sample; edit it to set HF_TOKEN or API_KEY if needed.'
  fi
}

# Read a setting from the process environment, then .env, then a default.
# Used by status/start messages; Compose still loads .env itself.
env_value() {
  local key="$1" default="${2:-}" line
  if [[ -n "${!key:-}" ]]; then
    printf '%s\n' "${!key}"
    return
  fi
  if [[ -f "$RECIPE_DIR/.env" ]]; then
    line="$(grep -E "^${key}=" "$RECIPE_DIR/.env" | tail -n 1 || true)"
    if [[ -n "$line" ]]; then
      printf '%s\n' "${line#*=}"
      return
    fi
  fi
  printf '%s\n' "$default"
}

# Resolve configuration and bind mounts from the repository, even from another cwd.
compose() {
  # Plain progress keeps image builds readable over SSH; the default BuildKit
  # UI can look frozen when the terminal is not a full TTY.
  docker compose --progress=plain --project-directory "$RECIPE_DIR" --env-file "$RECIPE_DIR/.env" -f "$RECIPE_DIR/compose.yaml" "$@"
}

container_id() {
  compose ps --all --quiet vllm 2>/dev/null || true
}
