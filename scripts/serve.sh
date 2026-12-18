#!/usr/bin/env bash
set -euo pipefail

# DGX Spark profile for mistralai/NemoChonk-Nano-95B-A7B-Preview. See THEORY.md.
# exec forwards shutdown to vLLM through Docker init.
#
# The pinned Mistral fork scans FP8 scale headers with a local-directory
# listing. A Hugging Face repo id is not a directory, so resolve Hub ids to
# the cached snapshot and keep the public served name as the repo id.
export PYTHONUNBUFFERED=1
model_id="${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
revision="${MODEL_REVISION:-734979ee6f2e51b194a223139ce58b00f7a6dde2}"
checkpoint="$model_id"
served_model_name=""

if [[ ! -d "$checkpoint" ]]; then
  echo "Resolving ${model_id} at revision ${revision} to a local checkpoint directory."
  echo 'The first download is about 63 GB; progress is printed below.'
  path_file="$(mktemp)"
  MODEL_ID="$model_id" MODEL_REVISION="$revision" SNAPSHOT_PATH_FILE="$path_file" python3 -u - <<'PY'
import os
import sys

from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

class FlushTqdm(tqdm):
    """Keep Hub download bars visible in Docker logs, which are not a TTY."""

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = False
        kwargs["file"] = sys.stderr
        super().__init__(*args, **kwargs)

path = snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    revision=os.environ["MODEL_REVISION"],
    token=os.environ.get("HF_TOKEN") or None,
    tqdm_class=FlushTqdm,
)
with open(os.environ["SNAPSHOT_PATH_FILE"], "w", encoding="utf-8") as handle:
    handle.write(path)
print(f"Checkpoint ready at {path}", flush=True)
PY
  checkpoint="$(cat "$path_file")"
  rm -f "$path_file"
  if [[ ! -d "$checkpoint" ]]; then
    echo "Checkpoint download did not produce a directory: ${checkpoint}" >&2
    exit 1
  fi
  served_model_name="$model_id"
fi

# SPARSE_MQA accepts auto, bfloat16, or fp8_ds_mla. Generic fp8 is the
# older recipe default and fails at attention init.
kv_cache_dtype="${KV_CACHE_DTYPE:-bfloat16}"
if [[ "$kv_cache_dtype" == fp8 ]]; then
  echo 'KV_CACHE_DTYPE=fp8 is not a SPARSE_MQA cache. Using bfloat16.'
  kv_cache_dtype=bfloat16
fi

args=(
  serve "$checkpoint"
  --host "${BIND:-0.0.0.0}"
  --port "${PORT:-8888}"
  --revision "$revision"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --tensor-parallel-size 1
  --enable-prefix-caching
  --max-model-len "${MAX_MODEL_LEN:-262144}"
  --max-num-seqs "${MAX_NUM_SEQS:-8}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.75}"
  --kv-cache-dtype "$kv_cache_dtype"
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
)
if [[ -n "$served_model_name" ]]; then
  args+=(--served-model-name "$served_model_name")
fi
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
fi
if [[ "${DISABLE_FLASHINFER_AUTOTUNE:-1}" != 0 ]]; then
  args+=(--disable-flashinfer-autotune)
fi
if [[ "${LANGUAGE_MODEL_ONLY:-0}" != 0 ]]; then
  args+=(--language-model-only)
fi
# b12x is the measured GB10 decode pick. auto restores the fork order,
# which prefers FlashInfer CUTLASS MXFP8 on SM12x.
mxfp8_linear_backend="${MXFP8_LINEAR_BACKEND:-b12x}"
if [[ "$mxfp8_linear_backend" != auto ]]; then
  args+=(--kernel-config.linear_backend_per_quant "{\"mxfp8\":\"${mxfp8_linear_backend}\"}")
fi
# B is the default: quantize leftover BF16 GDP/latent projections and the
# lm_head to MXFP8 at load. A keeps the BF16 lm_head. 0/0 restores stock BF16.
online_mxfp8="${ONLINE_MXFP8:-1}"
mxfp8_lm_head="${MXFP8_LM_HEAD:-1}"
if [[ "$mxfp8_lm_head" != 0 && "$online_mxfp8" == 0 ]]; then
  echo 'MXFP8_LM_HEAD=1 requires ONLINE_MXFP8=1. Enabling online MXFP8.'
  online_mxfp8=1
fi
export VLLM_ML5_ONLINE_MXFP8="$online_mxfp8"
export VLLM_ML5_MXFP8_LM_HEAD="$mxfp8_lm_head"
if [[ "$online_mxfp8" != 0 && "$mxfp8_lm_head" != 0 ]]; then
  echo 'Variant B: online MXFP8 GDP/latent projections and MXFP8 lm_head.'
elif [[ "$online_mxfp8" != 0 ]]; then
  echo 'Variant A: online MXFP8 GDP/latent projections, BF16 lm_head.'
else
  echo 'Stock BF16 GDP/latent projections and lm_head.'
fi
if [[ "${MTP_TOKENS:-1}" != 0 ]]; then
  args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS:-1}}")
fi
if [[ -n "${API_KEY:-}" ]]; then
  args+=(--api-key "$API_KEY")
fi
exec vllm "${args[@]}"
