# NVFP4 GEMM benchmark

- Time (Asia/Shanghai) — 2026-12-01T17:11:05+08:00
- GPU and driver — NVIDIA GeForce RTX 5090, 595.84
- CUDA — Cuda compilation tools, release 13.0, V13.0.88 Build cuda_13.0.r13.0/compiler.36424714_0
- cuBLASLt — 130101
- CUTLASS — 3e81d0d4, `examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu`
- CUTLASS 79a uses the stock kernel with this script's timing harness.
- All kernels use the same seeded NVFP4 inputs, FP32 accumulation and row-major BF16 output.
- All shapes use the same sampled CPU reference.
- 3 independent rounds per shape. Kernel order rotates between rounds.
- Each round uses 50 direct warmups, 1 graph warmup and 7 timed graph replays of 200 GEMMs.
- Median throughput is the median of round medians. The range covers every timed sample. Throughput uses 2 × M × N × K operations, with quantization, transfers and validation outside the timed region.

| M × N × K | Kernel | Median TFLOP/s | Min–max TFLOP/s | Passed rounds | cuBLASLt algorithm / workspace |
|---|---|---:|---:|---:|---|
| 2048 × 2048 × 2048 | nvfp4_gemm | 569.27 | 567.72–572.22 | 3/3 | — |
| 2048 × 2048 × 2048 | nvfp4_gemm_dbuf | 674.59 | 672.45–676.32 | 3/3 | — |
| 2048 × 2048 × 2048 | nvfp4_gemm_dbuf_swizzle | 811.48 | 810.22–812.98 | 3/3 | — |
| 2048 × 2048 × 2048 | nvfp4_gemm_dbuf_swizzle_l2cache | 817.89 | 816.11–821.30 | 3/3 | — |
| 2048 × 2048 × 2048 | nvfp4_gemm_cublaslt | 966.19 | 957.84–969.52 | 3/3 | 70 / 0 B |
| 2048 × 2048 × 2048 | cutlass_79a | 893.71 | 889.09–897.54 | 3/3 | — |
| 4096 × 4096 × 4096 | nvfp4_gemm | 674.77 | 671.14–676.15 | 3/3 | — |
| 4096 × 4096 × 4096 | nvfp4_gemm_dbuf | 769.66 | 763.82–784.26 | 3/3 | — |
| 4096 × 4096 × 4096 | nvfp4_gemm_dbuf_swizzle | 834.18 | 824.70–889.73 | 3/3 | — |
| 4096 × 4096 × 4096 | nvfp4_gemm_dbuf_swizzle_l2cache | 832.84 | 795.24–890.35 | 3/3 | — |
| 4096 × 4096 × 4096 | nvfp4_gemm_cublaslt | 1166.35 | 1078.56–1247.75 | 3/3 | 70 / 0 B |
| 4096 × 4096 × 4096 | cutlass_79a | 868.96 | 847.52–1109.38 | 3/3 | — |
| 8192 × 8192 × 8192 | nvfp4_gemm | 785.05 | 782.50–792.30 | 3/3 | — |
| 8192 × 8192 × 8192 | nvfp4_gemm_dbuf | 828.23 | 822.52–833.80 | 3/3 | — |
| 8192 × 8192 × 8192 | nvfp4_gemm_dbuf_swizzle | 879.61 | 876.09–883.03 | 3/3 | — |
| 8192 × 8192 × 8192 | nvfp4_gemm_dbuf_swizzle_l2cache | 913.32 | 908.14–919.97 | 3/3 | — |
| 8192 × 8192 × 8192 | nvfp4_gemm_cublaslt | 1119.52 | 1111.23–1133.68 | 3/3 | 70 / 0 B |
| 8192 × 8192 × 8192 | cutlass_79a | 1106.47 | 1100.85–1115.67 | 3/3 | — |
| 16384 × 16384 × 16384 | nvfp4_gemm | 684.57 | 676.84–700.97 | 3/3 | — |
| 16384 × 16384 × 16384 | nvfp4_gemm_dbuf | 644.33 | 640.67–646.64 | 3/3 | — |
| 16384 × 16384 × 16384 | nvfp4_gemm_dbuf_swizzle | 708.24 | 697.30–718.84 | 3/3 | — |
| 16384 × 16384 × 16384 | nvfp4_gemm_dbuf_swizzle_l2cache | 880.29 | 869.81–889.33 | 3/3 | — |
| 16384 × 16384 × 16384 | nvfp4_gemm_cublaslt | 1095.51 | 1085.74–1104.48 | 3/3 | 70 / 0 B |
| 16384 × 16384 × 16384 | cutlass_79a | 799.84 | 796.33–820.95 | 3/3 | — |

Source SHA-256 prefixes

- `nvfp4_gemm.cu` — `c4d6fcd73da1eee8`
- `nvfp4_gemm_dbuf.cu` — `de6caf464f9aac67`
- `nvfp4_gemm_dbuf_swizzle.cu` — `e06b0c5b62d94a83`
- `nvfp4_gemm_dbuf_swizzle_l2cache.cu` — `723cf7e67010f977`
- `nvfp4_gemm_cublaslt.cu` — `3723fa85cf53d58b`
- `79a_blackwell_geforce_nvfp4_bf16_gemm.cu` — `cecd7cfe7f4c32ee`
