#!/usr/bin/env bash
set -euo pipefail

# DGX Spark profile for mistralai/NemoChonk-Nano-95B-A7B-Preview. See THEORY.md.
# exec forwards shutdown to vLLM through Docker init.
args=(
  serve "${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
  --host "${BIND:-0.0.0.0}"
  --port "${PORT:-8888}"
  --revision "${MODEL_REVISION:-734979ee6f2e51b194a223139ce58b00f7a6dde2}"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --tensor-parallel-size 1
  --enable-prefix-caching
  --max-model-len "${MAX_MODEL_LEN:-262144}"
  --max-num-seqs "${MAX_NUM_SEQS:-8}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.75}"
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}"
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
)
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
fi
if [[ "${DISABLE_FLASHINFER_AUTOTUNE:-1}" != 0 ]]; then
  args+=(--disable-flashinfer-autotune)
fi
if [[ "${LANGUAGE_MODEL_ONLY:-0}" != 0 ]]; then
  args+=(--language-model-only)
fi
if [[ "${MTP_TOKENS:-1}" != 0 ]]; then
  args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS:-1}}")
fi
if [[ -n "${API_KEY:-}" ]]; then
  args+=(--api-key "$API_KEY")
fi
exec vllm "${args[@]}"
