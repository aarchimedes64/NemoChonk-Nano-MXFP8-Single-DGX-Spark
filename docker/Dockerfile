# syntax=docker/dockerfile:1
# Builds the Mistral-maintained vLLM fork that serves
# mistralai/NemoChonk-Nano-95B-A7B-Preview on one DGX Spark (GB10, SM121).
#
# The card pins fork commit 16916ca, which serves SM90 / SM100 / SM103 only.
# This image applies the SM12x Hopper-path patch, the online MXFP8 A/B patch,
# and compiles for 12.1.
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

ARG FORK_REPOSITORY=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
# Fork commit from the model card (2026-12-17). A digest is stronger than a
# branch name; record what actually booted.
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
# Upstream vLLM base commit pinned by the model card for the precompiled path.
ARG PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
# source: compile kernels for GB10. This is the Spark default.
# precompiled: install the pinned vLLM wheel. Faster, but not a GB10 build.
ARG INSTALL_MODE=source
# GB10 is compute capability 12.1. If the toolchain rejects 12.1, try 12.0.
ARG TORCH_CUDA_ARCH_LIST=12.1

# The vllm/vllm-openai base ships Python and the CUDA toolkit but no git,
# which both the clone below and VLLM_USE_PRECOMPILED's wheel resolution need.
# DeepGEMM's DeepJIT headers include elfutils/libdwfl.h, which libdw-dev provides.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates patch libdw-dev \
 && rm -rf /var/lib/apt/lists/*

COPY docker/sm12x-gb10.patch /tmp/sm12x-gb10.patch
COPY docker/online-mxfp8.patch /tmp/online-mxfp8.patch

WORKDIR /opt
RUN git clone --filter=blob:none "${FORK_REPOSITORY}" Mistral5-NemoChonk \
 && cd Mistral5-NemoChonk \
 && git checkout "${FORK_COMMIT}" \
 && git apply --verbose -p0 /tmp/sm12x-gb10.patch \
 && git apply --verbose -p0 /tmp/online-mxfp8.patch \
 && echo "Pre-installing the fork's declared build deps: --no-build-isolation" \
      "means pip cannot fetch them itself, and setup.py imports setuptools_rust" \
      "even in precompiled mode. Not requirements/build/cuda.txt verbatim:" \
      "that file pins torch==2.14.0 and would fight the base image's torch." \
 && pip install --no-cache-dir \
      "setuptools>=77.0.3,<81.0.0" "setuptools-scm>=8" "setuptools-rust>=1.9.0" \
      "cmake>=3.26.1" ninja "packaging>=24.2" wheel "jinja2>=3.1.6" \
 && if [ "${INSTALL_MODE}" = source ]; then \
      pip install -r requirements/build/cuda.txt; \
      export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"; \
    else \
      export VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="${PRECOMPILED_WHEEL_COMMIT}"; \
    fi \
 && pip install -e '.[runai]' --no-build-isolation \
 && git config --global --add safe.directory /opt/Mistral5-NemoChonk
