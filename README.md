# NemoChonk-Nano-95B-A7B-Preview on one DGX Spark

A single-command starter for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), built on the [Mistral-maintained vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) from the model card. It serves the official checkpoint (95.2 B total, 6.7 B active: MXFP4 packed routed experts, block FP8 elsewhere) on one GB10 and wraps that command in a persistent Docker Compose service.

The launch flags are the Spark profile in [THEORY.md](THEORY.md): the Mistral native loader trio, a 16-bit KV cache, one MTP draft, b12x MXFP8 linears, variant B online MXFP8 for the leftover BF16 GDP/latent projections and `lm_head`, and a memory budget that leaves host headroom on unified memory. That file is the bandwidth ceiling from the [inference-optimisation](https://github.com/sybil-solutions/inference-optimisation-skill) procedure, plus the config arithmetic the defaults follow. Measured decode, prefill, and the kernel profile are in [BENCHMARKS.md](BENCHMARKS.md). The image is built for GB10/SM121: it compiles the fork for `12.1` and applies the SM12x Hopper-path patch so MXFP4 experts use Humming instead of the SM100 CuTe kernels, plus the online MXFP8 patch for variants A and B. Read [THEORY.md](THEORY.md), "GB10 build", before your first boot.

The name says MXFP8 because that is the checkpoint's training precision. The official checkpoint still stores the GDP projections, latent MoE projections, and `lm_head` in BF16. Variant B quantizes those leftovers to MXFP8 at load. Details in [THEORY.md](THEORY.md).

The model runs detached from SSH. Docker restarts the container after process exits and when Docker starts again, unless you deliberately stopped it. Model downloads and the compilation caches live on the host and survive container recreation.

## Quick start

Run on the **DGX Spark**, with Linux/aarch64, the NVIDIA driver, Docker Engine, the NVIDIA Container Toolkit configured for Docker, and **Docker Compose v2.30 or newer**. Check `nvidia-smi`, `docker info`, and `docker compose version` first. Use a user with permission to run Docker; run the recipe consistently as that user so the same home-directory caches are used.

```bash
git clone https://github.com/aarchimedes64/NemoChonk-Nano-MXFP8-Single-DGX-Spark.git
cd NemoChonk-Nano-MXFP8-Single-DGX-Spark
cp .env.sample .env
chmod 600 .env
# Optional: edit .env to set HF_TOKEN and/or API_KEY.
./start.sh
```

If `.env` is missing, `start.sh` creates it with private permissions. The checkpoint is not gated, so no token is required; a `HF_TOKEN` only raises Hub download rate limits. The license is the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) (modified MIT; MaaS businesses and organizations above $1 B revenue need a separate agreement from Mistral). An older `.env` that still says `MXFP8_LINEAR_BACKEND=auto` keeps FlashInfer CUTLASS; set `b12x` or delete that line to take the measured default. An older `.env` without `ONLINE_MXFP8` and `MXFP8_LM_HEAD` takes variant B from Compose defaults after the image rebuild.

`./start.sh` builds the GB10 image if needed (the card's pinned fork commit, the SM12x patch, the online MXFP8 patch, and a source compile for `TORCH_CUDA_ARCH_LIST=12.1`), creates the service, and returns once the container starts. Build output is plain text so a first image build stays readable over SSH. The first source build can take a long time. The container itself then downloads the pinned checkpoint into the persistent Hugging Face cache, serves that local snapshot directory, and compiles kernels on first start. Download progress is printed in `./logs.sh`. The OpenAI model id stays `mistralai/NemoChonk-Nano-95B-A7B-Preview`. **Wait for the start command to finish before disconnecting**; image building happens before detachment. Once it returns, model download and initialization continue after SSH disconnects. First launch can take a long time; later launches reuse the caches. If you already created `.env` from an older sample, set `INSTALL_MODE=source` before rebuilding, and set `MAX_MODEL_LEN=524288` to take the 512K served window. An older `KV_CACHE_DTYPE=fp8` is remapped to `bfloat16` at serve time. Variant B needs that rebuilt image; changing only `.env` on an older image leaves the BF16 leftovers in place. The DeepGEMM compile needs `libdw-dev` in the image; rebuild after pulling that Dockerfile change.

The checkpoint is 63.3 GB (repo total 63,324,110,958 bytes at the pinned revision: four `consolidated-*.safetensors` shards, `params.json`, and the ~33.5 MB `tekken.json`) and the base image plus fork is on the order of tens of GB. Allow space for build and compile caches on top of that. Keep the HF cache on the Spark's NVMe. This recipe does not claim a measured free-disk minimum. Stop other large GPU workloads before starting.

## Everyday commands

```bash
./logs.sh                 # Follow startup/server logs; Ctrl-C only exits the viewer
./status.sh               # Container state, /health, and the last 20 log lines
./stop.sh                 # Graceful stop, up to 120 seconds; preserves caches
./start.sh                # Start again; also applies changes made to .env
./start.sh --pull         # Rebuild the image with fresh base layers and apply
./start.sh --no-launch    # Validate config without Docker Engine/GPU access
```

The scripts work from another directory too when invoked by their full path. Re-running `start.sh` with unchanged configuration leaves the running service alone. After changing the image, port, token, or memory settings in `.env`, run `start.sh` again so Compose can recreate the service.

For reboot recovery, Docker Engine must start at boot. On a typical systemd-based Spark installation:

```bash
sudo systemctl enable --now docker
```

`restart: unless-stopped` leaves a deliberately stopped service stopped across reboots. Use `./start.sh` to resume it. There is no second systemd service to install. See [Docker's restart-policy behavior](https://docs.docker.com/engine/containers/start-containers-automatically/).

## API and readiness

The default OpenAI-compatible endpoint is `http://SPARK_IP:8888/v1`. The served model id is `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Check readiness locally on the Spark:

```bash
curl --fail http://127.0.0.1:8888/health
curl --fail http://127.0.0.1:8888/v1/models
curl --fail http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"temperature":1.0,"top_p":1.0,"min_p":0.005,"reasoning_effort":"low"}'
```

The card's sampling defaults are `temperature` 1.0, `top_p` 1.0, `min_p` 0.005. Reasoning effort is per request: `low`, `high` (the default balance), or `max`. Tool calls stream as OpenAI-compatible deltas via the `mistral` tool-call parser.

If you set `API_KEY`, add `-H "Authorization: Bearer YOUR_API_KEY"` to the `/v1` requests. The health check does not require the key. Adjust the URL if you change `BIND` or `PORT`.

The default `BIND=0.0.0.0` exposes the API on every IPv4 interface. Set an `API_KEY` for clients on your network, or set `BIND=127.0.0.1` and use an SSH tunnel:

```bash
ssh -N -L 8888:127.0.0.1:8888 YOUR_USER@SPARK_IP
```

Then use `http://127.0.0.1:8888/v1` on your computer. `.env` is ignored by Git; avoid sharing `docker compose config` or `docker inspect` output because it can contain your tokens. `start.sh --no-launch` validates without printing those values.

## Configuration

Edit `.env`; exported shell variables take precedence over `.env`. Supported settings:

| Setting | Default | Purpose |
| --- | --- | --- |
| `IMAGE` | `nemochonk-nano-spark:preview` | Locally built image; a prebuilt aarch64 image of the same fork may be used |
| `HF_TOKEN` | Empty | Hub download token, optional (checkpoint is not gated) |
| `API_KEY` | Empty | Optional vLLM API authentication |
| `BIND` / `PORT` | `0.0.0.0` / `8888` | Listening address and port |
| `MODEL_REVISION` | `734979ee6f2e51b194a223139ce58b00f7a6dde2` | Checkpoint pin. `main` follows the Hub branch |
| `MAX_MODEL_LEN` | `524288` | Served context. Native window is 1,048,576 |
| `MAX_NUM_SEQS` | `8` | Maximum concurrent sequences. The last variant B boot reported about 3.08M KV tokens, enough for several full 512K streams |
| `MAX_NUM_BATCHED_TOKENS` | Unset | Optional prefill chunk. Unset keeps the engine default |
| `GPU_MEMORY_UTILIZATION` | `0.75` | vLLM memory budget on unified memory |
| `KV_CACHE_DTYPE` | `bfloat16` | 16-bit K/V cache. SPARSE_MQA rejects generic `fp8`; that value is remapped to `bfloat16` |
| `MTP_TOKENS` | `1` | MTP draft tokens. `0` turns speculation off. Card default is 3 |
| `DISABLE_FLASHINFER_AUTOTUNE` | `1` | Skip FlashInfer autotune during startup |
| `LANGUAGE_MODEL_ONLY` | `0` | `1` skips the vision encoder |
| `MXFP8_LINEAR_BACKEND` | `b12x` | MXFP8 dense-linear kernel. `b12x` is the measured GB10 decode pick. `auto` restores FlashInfer CUTLASS |
| `ONLINE_MXFP8` | `1` | `1` quantizes leftover BF16 GDP and latent projections to MXFP8 at load (variant A). `0` keeps those layers BF16 |
| `MXFP8_LM_HEAD` | `1` | `1` serves `lm_head` through an MXFP8 GEMM (variant B). Requires `ONLINE_MXFP8=1`. `0` with online MXFP8 is variant A |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `1800` | First start can pass the 600 s default |
| `BASE_IMAGE` | `vllm/vllm-openai:latest` | Base for `docker/Dockerfile` |
| `FORK_COMMIT` | `16916ca8d880…` | Pinned fork commit (model card, 2026-12-17) |
| `PRECOMPILED_WHEEL_COMMIT` | `5443de9e9754…` | Pinned upstream wheel commit for the card's precompiled path |
| `INSTALL_MODE` | `source` | GB10 default: compile the fork for `TORCH_CUDA_ARCH_LIST`. `precompiled` is the card's datacenter wheel path |
| `TORCH_CUDA_ARCH_LIST` | `12.1` | GB10 compute capability |

Full arguments are in `scripts/serve.sh`; runtime settings and mounts are in `compose.yaml`. The ceiling behind the memory, MTP, and context choices is in [THEORY.md](THEORY.md).

| Host path (default) | Container path | Override in `.env` |
| --- | --- | --- |
| `~/.cache/huggingface` | `/root/.cache/huggingface` | `HF_CACHE` |
| `~/.cache/vllm` | `/root/.cache/vllm` | `VLLM_CACHE` |
| `~/.cache/flashinfer` | `/root/.cache/flashinfer` | `FLASHINFER_CACHE` |
| `~/.triton` | `/root/.triton` | `TRITON_CACHE` |
| `~/.cache/torch` | `/root/.cache/torch` | `TORCH_CACHE` |

Cache overrides must be absolute paths with sufficient space. Compose creates missing bind-mount directories. Keep the checkout at its current path while using it: the serving script is mounted read-only into the container.

## Performance

Measured on one DGX Spark with this recipe, `reasoning_effort=low`, and tokens counted from server usage. Full samples, the MTP sweep, and the CUTLASS kernel profile are in [BENCHMARKS.md](BENCHMARKS.md). [THEORY.md](THEORY.md) is the bandwidth ceiling, not a substitute for those measurements.

| Config | c1 decode median | c4 aggregate |
| --- | ---: | ---: |
| FlashInfer CUTLASS MXFP8, MTP=1 | 23.96 tok/s | 69.51 tok/s |
| b12x MXFP8, MTP=1, BF16 GDP/latent/`lm_head` | **28.64 tok/s** | **78.09 tok/s** |

Those measurements are the stock-weight boots. Variant B is now the default because it cuts the leftover BF16 bytes those boots still read: GDP projections, latent MoE projections, and `lm_head`. This recipe has not yet rerun the panel on B. A community Spark recipe measured B faster than b12x-only on a different harness (MTP 3, temperature 0); treat that as a lead, then confirm on this box.

b12x remains the MXFP8 kernel default because that panel gained 19.5% single-stream decode at the same ~52% MTP acceptance. The same boot lost 18.5% on a 2785-token prefill and gained 3.0% on a 21521-token prefill. `MTP_TOKENS=0` fell to 17.63 tok/s; `MTP_TOKENS=2` landed at 23.04 tok/s and was rejected.

At a published 229 GB/s idle copy bandwidth on GB10, with one MTP draft and the measured 1.51 accepted length, the short-context ceiling is about 47 tok/s on the stock BF16 leftovers. Confirm anything you quote on your Spark before repeating it: median of at least six decode samples, tokens counted from the server's usage stats, and a note of the prompt and `reasoning_effort`.

The decode flags that move this box are already set: one MTP draft, a 16-bit KV cache, b12x MXFP8 linears, variant B online MXFP8, and the compile caches kept on disk. Further speed is the list at the end of [THEORY.md](THEORY.md). FlashInfer autotune (`DISABLE_FLASHINFER_AUTOTUNE=0`) is the prefill experiment; it lengthens the first boot. `MAX_NUM_BATCHED_TOKENS` is how you shorten the stall when one long prefill blocks other users. Rollback is `ONLINE_MXFP8=0` and `MXFP8_LM_HEAD=0`.

## Troubleshooting

- **`No safetensors files in mistralai/NemoChonk-Nano-95B-A7B-Preview`:** the pinned fork scans FP8 scale headers from a local checkpoint directory, and a Hub repo id is not a directory. Current `scripts/serve.sh` downloads the pinned revision and serves that snapshot. If an older container is still looping on this error, run `./stop.sh` and `./start.sh` so the bind-mounted serve script is picked up. No image rebuild is required.
- **`ML5 MXFP4 CuTe experts: kernel does not support current device cuda`:** the card's fork sends non-Hopper GPUs to SM100 CuTe kernels. GB10 is SM121. This image applies `docker/sm12x-gb10.patch` so SM12x uses the Hopper Humming path. Rebuild with `./start.sh --pull` after pulling this change. If an older `.env` still has `INSTALL_MODE=precompiled`, set `INSTALL_MODE=source`.
- **Variant B did not change decode:** the online MXFP8 path lives in `docker/online-mxfp8.patch`. An older image ignores `ONLINE_MXFP8` and `MXFP8_LM_HEAD`. Rebuild with `./start.sh`, then confirm the logs print `Variant B:` and `lm_head logits via an MXFP8 GEMM`.
- **`SPARSE_MQA needs a 16-bit or fp8_ds_mla KV cache, got 'fp8'`:** this backend rejects generic `fp8`. Current `scripts/serve.sh` uses `bfloat16` and remaps an older `.env` that still says `fp8`. Pull this change and run `./start.sh`. No image rebuild is required.
- **Missing-kernel errors at boot:** keep `INSTALL_MODE=source` and `TORCH_CUDA_ARCH_LIST=12.1`. If the toolchain rejects 12.1, try `12.0` and rebuild. To shrink the untested surface while triaging, boot with `MTP_TOKENS=0` and `LANGUAGE_MODEL_ONLY=1`, then re-enable one at a time.
- **Source build fails:** confirm the Spark has enough disk and that `INSTALL_MODE=source`. `INSTALL_MODE=precompiled` skips the GB10 compile and is only a fallback if the source build cannot finish. CUTLASS `long4` / `ulong4` deprecation warnings during the FlashAttention compile are expected. The build stops if DeepGEMM cannot find `elfutils/libdwfl.h`; current `docker/Dockerfile` installs `libdw-dev` for that header. Rebuild with `./start.sh` after pulling that change.
- **Startup is slow:** follow `./logs.sh`. The first `./start.sh` prints plain image-build output; after the container starts, download progress for the 63 GB checkpoint is in the logs. The health check permits a 60-minute initialization window, and `VLLM_ENGINE_READY_TIMEOUT_S` gives the engine 1800 s. A successful `/health` request marks the service healthy earlier. The first start JIT-compiles kernels; later starts reuse the mounted caches. Check disk space and Hugging Face access if downloading stalls.
- **`./logs.sh` says there is no container:** run `./start.sh` first. The viewer no longer waits forever when the service has not been created.
- **The machine freezes instead of exiting:** GB10 shares CPU and GPU memory, and a too-high `GPU_MEMORY_UTILIZATION` can lock the box rather than return an out-of-memory error. The default is 0.75; lower it if the host runs out of headroom. Power-cycle if it happens, then start again at the default.
- **KV cache too small to serve one request:** the vision encoder is loaded and eating the pool, or the served window is too long for the budget. Try `LANGUAGE_MODEL_ONLY=1`, or lower `MAX_MODEL_LEN`.
- **Unhealthy:** repeated health probes failed; Docker does not restart a container solely because it is unhealthy. Inspect the logs and fix the cause. To force a restart, run `./stop.sh` followed by `./start.sh`. `./stop.sh` waits up to 120 seconds so a prefill can drain.
- **Restarting/exited:** inspect logs for access errors, unsupported image arguments, disk exhaustion, or memory pressure. After fixing configuration, run `./start.sh` again. Restart policies do not repair configuration failures.
- **Port already in use:** stop the other server, or choose another `PORT`. Host networking uses the Spark's actual port directly.
- **No GPU / permission denied:** configure NVIDIA Container Toolkit for Docker and Docker group access on the Spark. This recipe targets Linux/aarch64 DGX Spark. Like the sibling recipes, this Compose file reserves the GPUs through the toolkit, with host IPC, instead of `--privileged`.
- **Remove the service:** run `docker compose down` from the checkout. Host caches remain; log history for the removed container does not. Logs rotate at three 20 MiB files per container.

`vllm/vllm-openai:latest` and the preview fork both move. After a successful deployment, record the image digest with `docker image inspect nemochonk-nano-spark:preview --format '{{.Id}}'` and pin `IMAGE` to it for repeatable deployments. Rebuilds are explicit with `./start.sh --pull`.

## Validation and sources

```bash
python3 -m unittest discover -s tests -v
bash -n start.sh stop.sh logs.sh status.sh scripts/common.sh scripts/serve.sh
docker compose --env-file .env.sample config --quiet
```

Tests check the Spark argument and environment profile, Compose configuration, build pins, and lifecycle commands using mock executables. They do not pull the image, download weights, or perform GPU inference. Actual readiness and a generation request must be verified on a DGX Spark.

The service layout follows [Qwen3.8-Flash-Next-FP4-Single-DGX-Spark](https://github.com/aarchimedes64/Qwen3.8-Flash-Next-FP4-Single-DGX-Spark) and [Qwen4-35B-A3B-FP8-Single-DGX-Spark](https://github.com/aarchimedes64/Qwen4-35B-A3B-FP8-Single-DGX-Spark). The engine command starts from the model card and its [Mistral fork README](https://github.com/mistral/Mistral5-NemoChonk-Preview): the Mistral loader trio, the Mistral parsers, and built-in MTP. The draft count, memory budget, and served window are the GB10 choices in [THEORY.md](THEORY.md). The online MXFP8 load path follows the Apache-2.0 A/B switches published in [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark). Model and container licenses remain those of their publishers.
