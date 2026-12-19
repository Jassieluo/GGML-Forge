# Quantization coverage and performance audit

This note records the quantized operator coverage of the Forge ops library and
the performance work done after measuring the CPU, CUDA and SYCL paths.

## Storage coverage

`include/ops/contracts/quantization.h` is the single source of truth:

- `ops_is_supported_quant_weight` lists the 13 quantized weight types:
  Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL,
  IQ4_XS, MXFP4.
- Conv weights (`conv1d_weight`, `conv_transpose1d_weight`, `conv2d_weight`,
  `conv_transpose2d_weight`, `conv3d_weight`, `conv_transpose3d_weight`)
  accept all 13 quantized types plus BF16/F16/F32. Layouts: channel rows for
  Conv1D/ConvTranspose1D, flexible rows for Conv2D, flattened rows for the
  remaining ConvND variants.
- Attention KV caches and `kv_cache_update` accept F32, F16, Q8_0 and Q4_0
  (`ops_validate_fused_attention` / `ops_validate_kv_cache_update`).
- Other ops take F32/F16 (BF16 on selected CPU/CUDA paths) only; capability
  probes remain the authority.

`tests/ops/conv_pool/test_ops_quantized_conv.cpp` covers all 13 types for
Conv1D/ConvTranspose1D on CPU/CUDA/SYCL (F32 and F16 activations plus grouped
ConvT), and `tests/ops/conv_pool/test_conv_nd.cpp` covers ConvND with the same
quantized families.

## Backend paths

- **CPU Conv1D**: quantized weights go through the tiled GEMM path: the weight
  tile is decoded with `ggml_type_traits::to_float` and fed to
  `ops_matmul_f32` (MKL SGEMM when BLAS is enabled). Small shapes use the AVX2
  microtile or generic decode paths.
- **CPU ConvND**: `execute_forward_tiled_gemm` / `execute_transposed_tiled_gemm`
  decode the weights once per call and run one MKL GEMM per position tile.
  Pointwise (k=1) quantized convolution has its own decode + GEMM path.
- **CPU attention**: quantized prefill goes through ggml-cpu's tiled flash
  attention (KV tiles are dequantized into the existing F32 scratch); decode
  uses the streaming kernel (vec_dot for K, `to_float` for V). The ops
  attention kernel dequantizes a compressed prefill cache once and then uses
  the materialized F32 kernel.
- **CUDA attention**: `attention_tiled_quantized_prefill_kernel` (8 warps per
  block, shared-memory K/V tiles) for prefill and, since the split-KV change,
  `attention_quantized_decode_split_kernel` + reduction for decode.
- **SYCL attention**: `AttentionTiledQuantizedPrefillSYCLKernel` (16 warps per
  group) for prefill; `AttentionQuantizedDecodeSplitSYCLKernel` +
  `AttentionQuantizedDecodeReduceSYCLKernel` for decode. F32 and quantized
  prefill use the composed path because it is faster than the SYCL flash
  attention kernel for these shapes (F16 KV stays on flash).

## Measured findings and fixes

Numbers from `tests/ops/benchmarks/benchmark_attention.cpp` on the development
machine (CPU, RTX 4060 Laptop, Intel SYCL device); they vary with machine
load but the relative gaps were reproducible.

| Path | Before | After |
|---|---:|---:|
| CPU attention prefill Q4_0 KV | ~5.8 ms | ~0.62 ms |
| CUDA attention decode Q4_0 KV | 315 us | 34 us |
| SYCL attention decode Q4_0 KV | 3263 us | ~450 us |
| SYCL attention prefill Q4_0 KV | 4.16 ms | 1.62 ms |
| CPU F32 ConvTranspose1D 256x64 k3 | 0.69 ms | 0.17 ms |
| CPU F32 ConvTranspose1D 512x256 k7 | 13.8 ms | 4.45 ms |
| CPU F32 conv2d 32x32x64 k3 forward | 1.64 ms | 1.47 ms |
| CPU F32 conv2d 32x32x64 k3 transpose | 1.60 ms | 1.18 ms |

- **Quantized KV attention** (`1a0c48d`, `71ab0b6`, `8e80348`): CPU prefill
  was falling into ggml-cpu's scalar one_chunk flash attention because the
  tiled path only accepted F32/F16 KV; extended the tiled path to quantized
  KV. CUDA/SYCL quantized decode used the single-warp streaming kernel; added
  split-KV partial (M, S, V) kernels and a reduction pass. SYCL prefill now
  avoids the slower flash attention kernel for F32/quantized KV.
- **F32 ConvTranspose1D** (`87d4a87`): the F32 path transposed the whole
  `[kW][C_out][C_in]` weight into a prepared buffer every call (~500 us of
  ~690 us). A contiguous unpacked weight already is the NN GEMM B operand, so
  it is passed directly via `ops_matmul_f32_nn`.
- **conv_nd F32 fill/store** (`05fc431`): the tiled GEMM paths ran the F32
  input-tile fill and transposed output store single-threaded while F16/BF16
  were already parallel.
- **conv_nd position map** (`759314c`): replaced the per-position div/mod map
  build with nested spatial loops (~50 us -> ~12 us on 32x32x64 k3).

## F16/BF16 conversion cost (found after the first audit pass)

`ggml_fp16_to_fp32()` is a software bit-twiddling routine; the CPU conv kernels
call it once per element. On the 256x64 k3 shapes this made F16 slower than
F32 even though the F32 path has no conversion at all:

- CPU conv1d F16/F16 weight tile build was ~200 us (as much as the ~170 us
  MKL GEMM). The F16 weight is `[kW][C_in][C_out]`, so building the
  `[oc][kW][C_in]` GEMM operand is a transpose. It now converts blocks of 64 ic
  rows with the row converter and transposes `[C_in][kW] -> [kW][C_in]` in L1
  (same for ConvTranspose1D `[kW][C_out][C_in]`).
- conv_nd F16 forward fill was ~690 us (vs ~210 us F32) and weight decode
  ~150 us (vs ~30 us). After switching to AVX2/F16C (`_cvtsh_ss`,
  `_mm256_cvtph_ps` row converter in `f16_convert.h`) the fill is ~155 us and
  the weight decode ~3 us; the forward benchmark went from ~1.04 ms to
  ~0.56 ms (32x32x64 k3).
- `ops_cpu_common.h` `read_val`/`write_val` now also use the F16C helpers, so
  other CPU ops with F16 element loops benefit too.

## Non-quantized implementation-quality findings (CPU)

- `ops.test_alias_free_activation --benchmark CPU` reported the fused CPU
  kernel at 0.67x of the composed graph (1.56 ms vs 1.04 ms, length 2048,
  channels 64, F32): the fused implementation was slower than just composing
  conv_transpose_1d + snake + conv_1d. The 12-tap upsample filter only uses
  every other tap per output parity, so the old per-sample branch loop is
  replaced by two six-tap dot products over a clamped input row computed
  once per (batch, channel). Fused 1.56 -> 0.18 ms (5.9x faster than the
  composed graph). Correctness tests pass for F32/F16 on CPU/CUDA/SYCL.

## F16 KV attention decode (after the quantized work)

The quantized decode split-KV kernels are generic over KType/VType via
`attention_load`, but the gates only enabled them for quantized caches. F16
KV caches fell into the old paths: CUDA F16 decode used cast-to-F32, and SYCL
used the same cast path. Enable the split-KV decode for F16 caches too
(CUDA: 47 -> 44 us mean, min 36 us; SYCL: ~560 -> ~445 us; max_error ~6-8e-8)
and keep the cast path for CUDA/SYCL F16 prefill and for SYCL F16 prefill.
F16 prefill continues to use the cast-to-F32 composed path where it is
faster.

## CPU attention F16 decode (streaming)

`compute_attention_streaming` had vectorized paths only for F32 and
quantized K/V; F16 K/V went through the scalar per-element `attention_row_value`
loop. Add AVX2 F16C dot/accumulate paths (`attention_dot_f16_avx2` and a
vector V accumulate) and use the hardware F16 row converter for the F16
prefill dequant block. CPU decode f16 ~30 -> ~25 us (now at or below f32).

## CUDA quantized conv: FP16 tensor-core path (F32 input)

The CUDA quantized conv GEMM dequantized weights to F32 and ran cuBLAS with
CUBLAS_COMPUTE_32F_FAST_TF32 (TF32 tensor cores). For F32 activations it now
dequantizes weights to half, casts the (contiguous) activation to half and
runs the same batch GEMM in FP16 with F32 accumulation (FP16 tensor cores).
ConvTranspose1D needs the mixed `col2im_1d_kernel_chunked<half, float>`
instantiation since the destination stays F32. Non-contiguous inputs keep
the old F32 path.

Measured (best of 3, CUDA0): q4_0 Conv 256x64 k3 35.8 -> 30.5 us;
ConvT 256x64 k3 36.1 -> 30.2 us; Conv 512x256 k7 204 -> 164 us;
ConvT 512x256 k7 218 -> 188 us.

## SYCL FP16 tensor-core attempt (reverted)

The same FP16-tensor-core conversion was tried for SYCL conv1d. oneMKL's
half GEMM is fast but its accumulation gives max diff 0.0044-0.0062 on the
K-quant cases, above the F32-input tolerance (2e-3); a custom
float-accumulating half-input GEMM is accurate but far slower (0.83 vs
0.43 ms at 256x64 k3, 15.5 vs 3.1 ms at 512x256 k7). Reverted: SYCL
quantized conv stays on the F32 dequant path. CUDA conv_nd's own
implicit-GEMM kernels got a pointwise fast path in the next section.

## CUDA conv_nd pointwise quantized fast path

Quantized conv_nd with kernel_volume == 1 (pointwise, stride 1, no padding)
fell into the generic WMMA quantized kernel. It now dequantizes the weight
to half, casts the F32 activation to half and feeds the cuBLAS pointwise
path (`launch_pointwise_conv_nd_cublas<half, half, float>`) via shallow
tensor copies. The function gained a separate OutputT template argument so
A/B are FP16 (FP16 tensor cores, F32 accumulation) while the destination
stays F32. This mirrors the conv1d/convT tensor-core path.

CUDA0, 32x32x256 k1: q4_0 forward 0.146 -> ~0.03-0.04 ms, transpose
0.121 -> ~0.03-0.05 ms (noisy, median ~0.033/0.035; F32 baseline ~0.03 ms).
The generic WMMA quantized kernel is still used for k>1, where it is already
faster than F32.

## SYCL conv_nd im2col + oneMKL

SYCL conv_nd used the 16x16 tiled implicit-GEMM / phase-GEMM SYCL kernels for
almost everything (2.4 ms for 2D 32x32x64 k3 vs 0.24 ms CUDA). Both the
forward and transposed paths now build an im2col / input×weight column matrix
and run oneMKL float GEMM per (batch, group), with a small gather or cast
kernel for the epilogue. Weights are packed to float (also for quantized
weights); F16 activations read to float through the im2col kernel, write to
a float scratch and convert back. The transposed path computes
col[i][oc*kv+k] = sum_ic input[i][ic]*w[ic][oc*kv+k] and gathers the taps
into the output; for F16 it is only used when input_volume <= 256 because
the old phase kernel was faster on the larger F16 maps (e.g. 3D 8x8x8x64).

SYCL0 before -> after (ms): 2D 32x32x64 k3 f32 forward 2.39 -> 0.86,
q4_0 forward 2.69 -> 0.84, f32 transpose 3.47 -> 1.41;
2D 16x16x256 k3 f32 forward 8.88 -> 1.50, q4_0 transpose 13.68 -> 1.99;
3D 8x8x8x64 k3 f32 forward 3.72 -> 1.46; k1 q4_0 forward 3.64 -> 0.61,
transpose 4.18 -> 0.89; f16 32x32x64 k3 forward 2.44 -> 1.42;
f16 16x16x256 k3 forward 9.1 -> 2.19, transpose 7.47 -> 2.95.

## Known remaining gaps

- GPU quantized convolution is also slower than F32 on the dev machine: CUDA
  Conv1D 256x64 k3 Q4_0 ~0.032 ms vs F32 ~0.018 ms; SYCL ~0.42 ms vs ~0.23 ms.
  Both backends dequantize the weights to F32 and run the same cuBLAS / oneMKL
  GEMM, so the dequantization is pure overhead. A quantized GEMM would be
  needed to beat F32.
- The quantized conv benchmark used a single warm-up call; the first case on a
  device (always Q4_0 Conv 256x64) measured ~6x slower than the same shape
  later in the run (clock ramp / cuBLAS heuristic warm-up). The benchmark now
  does three warm-up calls.
- CPU quantized conv is still slower than F32 on the dev machine (e.g.
  Conv1D 256x64 k3: Q4_0 ~0.21 ms vs F32 ~0.13 ms). Profiling shows the MKL
  SGEMM on dequantized weights dominates (~60-190 us) while dequantization is
  only ~20-40 us. A quantized `vec_dot` GEMM (ggml-cpu traits) was tried and
  was not faster (AVX2 build vs MKL's runtime AVX512 dispatch), so it was not
  kept.
- CUDA decode Q4_0 (34 us) and SYCL decode Q4_0 (~450 us) are still slower
  than the F32 path (18 us / 288 us).
- SYCL Q4_0 prefill is at parity with the baseline (dequantize + composed
  path), not faster; the ops-sycl tiled quantized kernel measured slower for
  that shape (5.7 ms).
