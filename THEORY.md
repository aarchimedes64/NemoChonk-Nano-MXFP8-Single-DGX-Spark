# Bandwidth ceiling for NemoChonk-Nano-95B-A7B-Preview on one DGX Spark

This file is the ceiling step from [inference-optimisation](https://github.com/sybil-solutions/inference-optimisation-skill). Decode is limited by how many bytes each token reads. The numbers below are that arithmetic. Measured decode, prefill, MTP acceptance, and the CUTLASS kernel profile are in [BENCHMARKS.md](BENCHMARKS.md). Copy bandwidth on this Spark was not measured; the ceilings still use the published 229 GB/s figure.

Re-run the decode table with the skill's `scripts/ceiling.py` and [`theory/ceiling.json`](theory/ceiling.json). `peak_tflops` is 0 in the JSON because no GEMM peak was measured, so the prefill lines are 0 and are not a ceiling.

## Hardware figure used

DGX Spark is a GB10 with 128 GB of unified LPDDR5X. NVIDIA's bus peak is 273 GB/s. A published idle CUDA copy of a 128 MB buffer on GB10 measured 229 GB/s ([NVIDIA developer forum](https://forums.developer.nvidia.com/t/the-ddr-bandwidth-is-significantly-lower-than-the-claimed-273gb-s/363238), March 2026). The ceilings use 229 GB/s. Scaling them by 273/229 raises every entry about 19% if you prefer the spec sheet. Clocks under load were not measured.

## Precision, honestly named

The repository is named MXFP8 because that is the checkpoint's **training** precision (the card: trained "at MXFP8 precision" with Muon). What decode reads at inference is narrower, from [`params.json`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) at `734979ee6f2e51b194a223139ce58b00f7a6dde2`:

- routed experts: MXFP4 (`moe.experts_fake_quant: "mxfp4"`, `converted.PackMxfp4RoutedExperts: true`),
- everything else quantized: block FP8 e4m3 with UE8M0 scales (`qformat_weight: "fp8_e4m3"`, `quantize_attn_projections: true`),
- the checkpoint asks for FP8 KV and an FP8 DSA indexer (`dsa.fp8_kv_cache`, `dsa.fp8_indexer`). This recipe serves a 16-bit KV cache because SPARSE_MQA rejects generic `fp8`.

## What one token reads

The repo total at the pinned revision is 63,324,110,958 bytes across four `consolidated-*.safetensors` shards plus the index, `params.json`, and `tekken.json` (~33.5 MB tokenizer). **The safetensors headers were not read here**, so the split below is config arithmetic, not a header sum — the first thing to do on a Spark is confirm it against `consolidated.safetensors.index.json`:

| Component | GB (estimated) | Read on a text decode step |
| --- | ---: | --- |
| Routed experts, 512 per layer × 72 layers, MXFP4 | ≈ 56.3 | 10 of 512 + latent routing |
| Attention (28 DSA layers), GDP (32 layers), conv, norms | ≈ 1.9 | all |
| Shared experts (1 per layer) + routers | ≈ 1.3 | all |
| LM head (untied, 262,144 × 3072, FP8) | 0.805 | all |
| Token embedding (same shape) | 0.805 | one row |
| Vision encoder (30 layers, 2048 hidden) | ≈ 1.4 | only when an image is processed |
| MTP module (1 MoE layer, depth 3) | ≈ 0.5 | draft steps only |

Always-read dense bytes, including the LM head, are about 4.0 GB. Active routed experts add 56.3 × 10/512 ≈ 1.10 GB. Short-context target traffic is about 5.1 GB per forward, which is consistent with the card's 6.7 B active parameters averaging below 1 byte each thanks to MXFP4 experts.

The draft module is one MoE layer; its active cost at 10 of 512 experts is estimated at 0.12 GB, and it re-reads the same 0.805 GB LM head per draft position (shared with the target — confirm on boot logs). `theory/ceiling.json` uses those numbers. **The acceptance lengths (1.8 at one draft, 2.5 at three) are assumptions, not measurements.** The checkpoint trains MTP from scratch at depth 3, so acceptance should be good, but nobody has published a GB10 sweep for this checkpoint.

KV bytes: the DSA full-attention layers are MQA (1 KV head, head_dim 256), so K+V at 16-bit is 1,024 bytes per token per layer. The FP8 DSA indexer (4 heads × 128) is estimated at another 512 — 1,536 bytes per token per attention layer. `hybrid_layer_pattern` in `params.json` parses to 28 `E` entries against a 72-layer config, so the 28-layer count is another estimate: confirm it against the engine's KV-size line at boot before quoting anything downstream. At 28 layers: 43,008 bytes per token — 11.27 GB for a 262,144-token stream, 45.10 GB for a full 1M stream. Block padding, GDP recurrent-state slots, and MTP state make the engine's pool larger than the payload.

## Decode ceiling at 229 GB/s

Single stream, aggregate tokens/s. Each column is the context length the KV read is charged at. KV is charged per verified row.

| Drafts | Accepted length (assumed) | 4K | 32K | 128K | 256K |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 43 | 35 | 21 | 14 |
| 1 | 1.8 | 55 | 41 | 22 | 14 |
| 3 | 2.5 | 48 | 34 | 17 | 10 |

One draft is the highest short-context ceiling, and three drafts fall below it even with the optimistic 2.5 acceptance — the same ordering as the published GB10 sweep on the sibling Qwen4 recipe. That is the arithmetic behind `MTP_TOKENS=1`, against the card's datacenter default of 3. If measured acceptance at three drafts is far better than 2.5, the ordering can flip; that is exactly the A/B the skill's loop is for.

At four streams the same formula gives short-context bounds near 420 tok/s with drafts off and 390 with one draft, assuming the whole 229 GB/s goes to useful traffic. They are bounds, not targets.

## What that fixes in the launch command

- **The Mistral native loader trio.** The checkpoint ships `consolidated-*.safetensors` + `params.json` + `tekken.json`, not the HF-transformers layout. `--tokenizer-mode mistral --config-format mistral --load-format mistral` (with `mistral-common >= 2.0.0rc1`) is what makes the card's serve command work. Quantization is auto-detected from the checkpoint; no `--quantization` flag, per the card. The pinned fork's FP8-scale header scan lists a local directory, so this recipe resolves the Hub id to the cached snapshot and keeps `--served-model-name` as the Hub id.
- **16-bit KV.** SPARSE_MQA accepts `bfloat16` or `fp8_ds_mla`, and rejects generic `fp8`. This recipe uses `--kv-cache-dtype bfloat16`.
- **One MTP draft.** The card serves at 3 on datacenter cards where the draft LM head is nearly free. On a 229 GB/s bus it is not; the ceiling table orders 1 above 3 at every context. The Spark sweep kept 1: drafts-off fell to 17.63 tok/s, and 2 drafts landed at 23.04 tok/s. See [BENCHMARKS.md](BENCHMARKS.md).
- **b12x MXFP8 linears.** This fork's `auto` order prefers FlashInfer CUTLASS on SM12x. On the same Spark panel, `MXFP8_LINEAR_BACKEND=b12x` raised c1 decode from 23.96 to 28.64 tok/s. Short prefill on a 2785-token prompt fell; the default follows decode.
- **Variant B online MXFP8.** The checkpoint still stores GDP projections, latent MoE projections, and `lm_head` in BF16. Default `ONLINE_MXFP8=1` and `MXFP8_LM_HEAD=1` quantize those leftovers at load with the checkpoint's own 1×32 e8m0 scale rule, then run them on the same b12x MXFP8 path. Variant A keeps the BF16 `lm_head`. `ONLINE_MXFP8=0` and `MXFP8_LM_HEAD=0` restore the measured stock-weight boot. This recipe has not yet rerun the Spark panel on B.
- **Utilization 0.75 and eight sequences.** The budget is 0.75 × 128 GB ≈ 96 GB; weights, vision encoder, and activation overhead take roughly the first 70 GB, leaving a KV pool on the order of 25–30 GB — about 580K–700K cache tokens at 16-bit, i.e. two full 256K streams. Eight concurrent requests fit when they are chat-length. vLLM compares `gpu_memory_utilization` against free host memory on unified memory; leave headroom rather than pushing toward the freeze zone.
- **Served window 262,144, not 1M.** The native window is 1,048,576, and the card's command uses it; a single 1M stream would claim ~45 GB of KV by itself and the ceiling there is ~4 tok/s with one draft. This recipe serves 256K and does not claim the full window. A short request still reads KV only for its own tokens.
- **Prefix caching, persisted compile caches, and a 1800 s engine-ready timeout.** The first start JIT-compiles SM121 kernels (FlashInfer, Triton, torch); the Hugging Face, vLLM, FlashInfer, Triton, and Torch caches are bind-mounted so that work survives container recreation.

## GB10 build

The [Mistral fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) validates SM90 / SM100 / SM103. GB10 is SM121. The card's pinned commit sends every non-SM90 GPU to FlashInfer CuTe MXFP4 kernels, which support only SM100/SM103, and that is the `ML5 MXFP4 CuTe experts: kernel does not support current device cuda` boot failure.

This recipe builds for GB10:

1. `INSTALL_MODE=source` and `TORCH_CUDA_ARCH_LIST=12.1`, so the image compiles for SM121 rather than installing the card's datacenter wheel.
2. [`docker/sm12x-gb10.patch`](docker/sm12x-gb10.patch), the SM12x changes from [Mistral5-NemoChonk-Preview#7](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7): route capability family 12 to the Hopper Humming MXFP4 path, select Humming for clamped ReLU² experts, and accept sparse-MQA on compute capability major 12.
3. [`docker/online-mxfp8.patch`](docker/online-mxfp8.patch), the load-time MXFP8 path for leftover BF16 GDP/latent projections and `lm_head`. The switches are `ONLINE_MXFP8` and `MXFP8_LM_HEAD`.

A DGX Spark boot of this recipe reported Humming experts, Triton sparse-MQA, and BF16 KV. `LANGUAGE_MODEL_ONLY=1` and `MTP_TOKENS=0` remain the fastest ways to shrink the untested surface while triaging a later boot failure.

## Measured on the Spark

[BENCHMARKS.md](BENCHMARKS.md) records the 2026-12-18 panel: CUTLASS MTP=1 c1 median 23.96 tok/s, b12x MTP=1 c1 median 28.64 tok/s, MTP acceptance about 1.51–1.52, and a CUTLASS decode profile in which MXFP8 linears, BF16 GEMMs, and the LM head dominated Humming and sparse-MQA. That panel served the checkpoint's BF16 GDP/latent/`lm_head` leftovers. Variant B is now the default and is not in that table yet. Load, chat, reasoning, tools, vision, long-context retrieval, startup, and peak memory were not part of that panel.

Levers still open, in the order the skill ranks them:

- **Prefix-cache hits on a long document.** Caching is already on. The second turn over the same 256K prompt should skip the prefill. Confirm `cached_tokens` is greater than 0 before looking at kernels.
- **Short-prefill recovery after b12x.** The 2785-token prefill fell from 2307 to 1880 tok/s on the b12x boot. Decode is the default trade.
- **Measure variant B on this Spark.** B is the default, and the 28.64 tok/s panel is the earlier b12x boot with BF16 GDP/latent/`lm_head`. Rerun the same 6×512 c1 panel after the image rebuild.
- **Draft LM-head pruning.** The draft step rereads the full head per position. Variant B already stores that head as MXFP8. The CUTLASS profile measured about 9.0 ms in the BF16 LM-head GEMV and 6.9 ms in a second once-per-step vocab GEMM.
- **FlashInfer autotune.** `DISABLE_FLASHINFER_AUTOTUNE=1` matches the sibling recipes and shortens the first start; 0 is the prefill experiment and lengthens the first boot.
- **Vision encoder.** Text-only users get its ~1.4 GB back as KV with `LANGUAGE_MODEL_ONLY=1`.
- **Prefill chunk size.** `MAX_NUM_BATCHED_TOKENS` is unset, so the engine default stands. Set it when one 256K prefill stalls other users; smaller chunks shorten the stall and cost some prefill throughput.
