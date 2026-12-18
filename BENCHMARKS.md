# Measured Spark benchmarks

These numbers are from one DGX Spark (GB10, SM121) serving this recipe. They are medians or single-run panel results, not a ceiling. The bandwidth arithmetic is in [THEORY.md](THEORY.md).

## Method

- Endpoint: OpenAI-compatible `/v1/chat/completions` on the live server
- Harness: the [inference-optimisation](https://github.com/sybil-solutions/inference-optimisation-skill) `bench.py` panel
- Decode: median of 6 × 512-token completions, concurrency 1
- Sampling: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort=low`
- Token counts: server `usage`, not streamed chunks
- Context window: 262144
- KV cache: `bfloat16`
- Date: 2026-12-18

Prefill rates use the harness filler. The requested ~4K and ~32K prompts actually tokenized to 2785 and 21521 tokens.

## Decode hill-climb

The first boot used the recipe defaults of that day: `MTP_TOKENS=1`, BF16 KV, FlashInfer CUTLASS MXFP8 linears (`MXFP8_LINEAR_BACKEND=auto`).

| Config | c1 decode median | c1 samples | c4 aggregate | TTFT short | Prefill 2785 | Prefill 21521 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| CUTLASS, MTP=1 | 23.96 tok/s | 26.22, 24.32, 22.55, 22.94, 26.70, 23.61 | 69.51 tok/s | 349.7 ms | 2307 tok/s | 2892 tok/s |
| CUTLASS, MTP=0 | 17.63 tok/s | 17.67, 17.65, 17.63, 17.63, 17.63, 17.63 | 63.01 tok/s | 359.3 ms | 2047 tok/s | 2922 tok/s |
| CUTLASS, MTP=2 | 23.04 tok/s | 23.26, 24.30, 20.05, 22.81, 26.57, 22.16 | 64.99 tok/s | 401.0 ms | 1794 tok/s | 2843 tok/s |
| b12x, MTP=1 | **28.64 tok/s** | 28.46, 28.83, 26.78, 29.13, 31.16, 27.95 | **78.09 tok/s** | 376.9 ms | 1880 tok/s | 2979 tok/s |

MTP acceptance on the CUTLASS MTP=1 panel: 1737 / 3398 = 51.1%, accepted length 1.51. On the b12x panel: 1761 / 3375 = 52.2%, accepted length 1.52. The b12x decode gain is not an acceptance change.

| Change | c1 vs CUTLASS MTP=1 | Decision |
| --- | ---: | --- |
| `MTP_TOKENS=0` | −26.4% | Reject |
| `MTP_TOKENS=2` | −3.8% | Reject; higher acceptance did not raise tok/s |
| `MXFP8_LINEAR_BACKEND=b12x` | **+19.5%** | Keep |

b12x raised c4 aggregate 12.3%. Short prefill on the 2785-token prompt fell 18.5%. The 21521-token prefill rose 3.0%. A second CUTLASS control was not rerun after the b12x boot; the +19.5% c1 gap is outside the earlier ±5–10% noise band.

At the measured 1.51 accepted length, the short-context decode ceiling in THEORY.md is about 47 tok/s on a published 229 GB/s copy bandwidth. The CUTLASS baseline was about 51% of that ceiling. b12x is about 61%.

## Decode profile, CUTLASS boot

Torch profiler, CUDA graphs on, one short request: 22 prompt tokens, 115 completion tokens, 77 decode steps, 45.8 ms mean GPU time per step.

| Path | Share of kernel time | Notes |
| --- | ---: | --- |
| BF16 WMMA GEMMs | 25.8% + 2.1% | 93 + 61 calls per decode step |
| FlashInfer MXFP8 SM120 GEMM | 25.0% | 94 calls per step; CUTLASS path |
| BF16 GEMV | 13.6% | 9.04 ms each; LM-head sized |
| Second BF16 vocab GEMM | 10.1% | 6.87 ms each; once per decode step |
| Humming MXFP4 experts + input quant | 16.7% | 29 MoE layers |
| Sparse-MQA, DSA indexer, GDP recurrent | ~1% | Short-context decode |

The 94 MXFP8 calls match this model's 88 main + 6 MTP dense linears. That profile is why the next A/B was b12x rather than another Humming or sparse-MQA change.

## Variant B, not yet measured here

The recipe default is now variant B: `ONLINE_MXFP8=1`, `MXFP8_LM_HEAD=1`, b12x MXFP8 linears, MTP=1, BF16 KV. That boot quantizes leftover BF16 GDP projections, latent MoE projections, and `lm_head` at load. The table above is the earlier stock-weight panel. Rerun the same method after rebuilding the image before quoting a B tok/s from this repository.

## What these numbers are not

- Not a multi-Spark or multi-day average
- Not a 256K-context decode measurement
- Not a measurement of published 229 GB/s copy bandwidth on this box
- Not a claim that short prefill is faster on b12x
- Not a measurement of variant A or variant B on this recipe
