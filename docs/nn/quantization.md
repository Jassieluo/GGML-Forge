# Quantization Runtime

Artifact storage is kept separate from backend compute representation. The
loader validates storage against a parameter's declared usage; it never
dequantizes or guesses a layout.

## Parameter storage contract

`Parameter::Usage` maps to `ggml_ops_ext::ops_direct_storage_capability(usage)`
in `include/ops/contracts/quantization.h`, which returns the accepted direct
storage types and one `ops_weight_layout`:

| Usage | Direct storage types | Layout |
| --- | --- | --- |
| `linear_weight`, `opaque_storage` | all 16 types below | `native` |
| `embedding_weight` | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16, F16, F32 | `native` |
| `conv1d_weight`, `conv_transpose1d_weight` | all 16 | `channel_rows` |
| `conv2d_weight` | all 16 | `flexible_rows` (channel or flattened) |
| `conv_transpose2d_weight`, `conv3d_weight`, `conv_transpose3d_weight` | all 16 | `flattened_rows` |
| `generic`, `relative_position` | F16, F32 | `native` |
| `bias`, `norm_affine`, `scalar`, `lookup_table` | F32 | `native` |

The 16 direct storage types are Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32. The list is an
execution contract, not an export preference: every listed type is consumed
directly by the operator on its supported backends. Q4_K_M is an export policy
(Q4_K with Q8_0/F16 fallbacks), not a GGML tensor type.

`Parameter::storage_capability()` / `supports_direct_storage(type)` expose the
same contract; `io::ModelSchema` records it for converters and diagnostics.

## Layouts

- `native` — GGML's native row layout, no transform.
- `channel_rows` — Conv1D weight logical `[K, Cin, Cout]` is stored as
  `[Cin, K, Cout]` (layout axes `{1, 0, 2}`) so each quantization row is block
  aligned.
- `flattened_rows` — spatial kernel dims and input channels are flattened into
  the row dimension; the logical shape is preserved in `logical_shape`
  metadata.
- `flexible_rows` — 2D convolution accepts either channel-row or
  flattened-row storage.

`io::TensorInfo` carries `storage_type`, `storage_shape`, `logical_shape`, and
`tensor::Layout`; the loader compares the logical shape with the parameter
expectation and rejects wrong layouts, non-block-aligned quantized rows, and
storage types outside the capability list.

## Compute policy

`runtime::ComputePolicy` selects graph-time numeric behavior:

- activations default to F32 (`activation_type`);
- `cast_f16_weights_on_cpu` / `cast_f16_inputs_on_cpu` promote F16 to F32 on
  CPU where matmul kernels need it;
- `accumulation_precision` (`GGML_PREC_F32` by default) keeps matmul and
  normalization accumulation in F32;
- presets: `default_policy()`, `fast_cpu()`, `gpu_f16()`,
  `for_backend(backend, prefer_f16_on_gpu)`.

KV cache storage accepts F32, F16, Q8_0, and Q4_0 when `head_dim` satisfies
the format block size. Low-bit activations are not used.

## Loading rules

- `io::load_into` is strict by default: missing required parameters, unexpected
  source tensors, duplicates, logical shape mismatches, and unsupported
  storage are errors.
- Optional parameters may be absent; tied parameters resolve after binding.
- Weights are uploaded into backend-resident storage owned by the attached
  `io::StateDict`; model sessions share only these immutable weights.
- A backend that cannot consume a stored type directly must either get kernel
  support or conversion must pick another storage type. There is no hidden
  dequantization fallback.
