# Extending Forge Ops

## Decide whether a new Forge op is justified

Add a Forge virtual operator only when at least one condition holds:

- GGML has no equivalent semantics;
- several nodes can be fused to remove large intermediates or kernel launches;
- inference needs a direct quantized path GGML cannot express;
- a common operation needs consistent CPU/CUDA/SYCL shape rules;
- model code would otherwise contain backend-specific branches.

Do not add a virtual op for a mature native GGML primitive just to make the
name look like PyTorch. Expose it through `nn::functional` instead. Embedding is
a Forge public semantic wrapper that intentionally keeps native GET_ROWS.

## Files involved

```text
include/ops/contracts/<op>.h          semantic contract
include/ops/virtual_ops.h             virtual op id enum and node helpers
include/ops/validation.h              contract validation routing
include/ops/params.h                  node parameter structs and extractors
include/ops/kernel.h                  kernel registration, probe, dispatch, hook lifecycle
include/ops/builders.h                public ggml_ops_* graph builder declarations
include/ops/ops.h                     umbrella header (includes the above)
src/ops/core_ops/ops_<op>.cpp         public graph builder and fallback
src/ops/ops-cpu/<op>.cpp              CPU kernel
src/ops/ops-cuda/<op>.cu              CUDA kernel
src/ops/ops-sycl/<op>.cpp             SYCL kernel
src/ops/ops-*/ops_*.{cpp,cu}          declarations, probes, registry entries
src/ops/ops-*/CMakeLists.txt          backend source lists
src/ops/CMakeLists.txt                core wrapper source
tests/ops/<domain>/test_<op>.cpp      reference and backend tests
tests/ops/CMakeLists.txt              test registration
include/nn/functional/...             optional NN surface
docs/ops/api*.md                      English and Chinese API updates
```

An operator may intentionally use native GGML or support fewer backends, but
that decision and its fallback behavior must be explicit and tested.

## 1. Define semantics and parameter encoding

The contract is the single source of truth for input order and optional inputs,
logical layout, shape inference, dtype/quantized-storage rules, public config
validation, `op_params` encoding/decoding, and output validation.

```cpp
// include/ops/contracts/example.h
namespace ggml_ops_ext {

struct ops_example_config { int32_t axis = 0; float scale = 1.0f; };
struct ops_example_encoded_params { int32_t axis = 0; float scale = 1.0f; };
static_assert(sizeof(ops_example_encoded_params) <= 64);

inline bool ops_encode_example(
    const ops_example_config& config, ops_example_encoded_params& encoded) {
    if (config.axis < 0 || config.axis >= GGML_MAX_DIMS) return false;
    encoded = {config.axis, config.scale};
    return true;
}

inline ops_status ops_validate_example(const ops_request& request) {
    if (!request.srcs || request.n_srcs < 1 || !request.srcs[0]) {
        return ops_status::error(ops_status_code::invalid_request, "Example input is missing");
    }
    // Decode params, validate source shape/type, then validate request.output
    // when it is non-null.
    return ops_status::ok();
}

} // namespace ggml_ops_ext
```

GGML reserves 64 bytes for `op_params`: never store pointers, host objects,
`size_t`, or ABI-dependent structures. Use fixed-width fields and `memcpy` for
bit transport; validate overflow before narrowing. Backends must call the
shared contract — a CUDA or SYCL kernel must not accept a shape CPU rejects or
reinterpret axis/padding order.

## 2. Reserve a virtual operator ID

Add a value before `GGML_OP_OPS_VIRT_COUNT` in `ops_virt_op_type`. Virtual IDs
start at 2000. Because the enum crosses shared-library boundaries, rebuild all
Forge Ops backends after changing it. Add validation routing in
`ops_validate_request_contract` or use a dedicated probe (as ConvND, PoolND,
PadND, ResizeND do).

## 3. Implement the public graph builder

The core wrapper validates inputs/config, probes the selected backend, creates
the output shape, stores encoded parameters, and defines fallback policy.

```cpp
ggml_tensor* ggml_ops_example(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_example_config& config,
    ggml_backend_t backend) {
    if (!ctx || !input) return nullptr;

    ggml_ops_ext::ops_example_encoded_params params;
    if (!ggml_ops_ext::ops_encode_example(config, params)) return nullptr;

    ggml_tensor* sources[] = {input};
    if (ggml_ops_backend_supports_op(
            backend, ggml_ops_ext::GGML_OP_OPS_VIRT_EXAMPLE,
            sources, 1, &params, sizeof(params))) {
        int64_t shape[GGML_MAX_DIMS] = {
            input->ne[0], input->ne[1], input->ne[2], input->ne[3]};
        ggml_tensor* output = ggml_ops_ext::ops_new_virtual_node(
            ctx, ggml_ops_ext::GGML_OP_OPS_VIRT_EXAMPLE,
            input->type, ggml_n_dims(input), shape, 1, sources);
        ggml_set_op_params(output, &params, sizeof(params));
        return output;
    }

    // Return a semantically equivalent GGML composition when one exists.
    // Otherwise return nullptr. Never move the op to CPU implicitly.
    return nullptr;
}
```

Fallback order belongs here, not in model code. A fallback must preserve
shape, dtype, masking, mutation, and dependency semantics, and must not create
a prohibitive workspace merely to avoid returning `nullptr`.

## 4. Implement backend kernels

The convenience form is a boolean entry point adapted by `make_ops_kernel`:

```cpp
bool ops_cpu_op_example(ggml_backend_t backend, ggml_tensor* node) {
    if (!node) return false;
    ops_request request{
        ggml_backend_get_device(backend),
        GGML_OP_OPS_VIRT_EXAMPLE,
        node->src, 1, node->op_params, sizeof(node->op_params), node};
    if (!ops_validate_example(request)) return false;
    // Execute.
    return true;
}
```

Implement an `ops_kernel_execute_t` returning `ops_status` directly when the
kernel needs richer errors or `ops_execution_context` resources.

- **CPU**: read thread count via `ggml_ops_ext::cpu::backend_thread_count(backend)`
  (never a process-global setting); parallelize outer independent work; keep
  temporary storage bounded per worker/tile; dispatch dtype and quantization
  outside hot loops; do not expand a complete quantized weight tensor.
- **CUDA**: get device/stream from `ops_cuda_common.cuh`; set the device before
  launch; use stream-ordered temporary allocation; report launch errors but do
  not call `cudaDeviceSynchronize` inside the op; route by capability, never
  product name or PCI ID.
- **SYCL**: get the queue via `ops_sycl.h` bridge functions; submit
  asynchronously; bound local memory/work-group size to the targeted
  architecture; probe subgroup assumptions; keep Forge kernels in
  `ggml_ops_ext_sycl` and do not patch upstream GGML.

All backends must support nontrivial lengths that cross tile boundaries and
implement exact boundary semantics.

## 5. Add probes and registry entries

Each backend (`ops_cpu.cpp`, `ops_cuda.cu`, `ops_sycl.cpp`) needs an entry-point
declaration, a probe (or shared contract probe), a named kernel table entry,
and its source in that backend's CMake list.

```cpp
static ops_probe_result supports_example(const ops_request& request) {
    const ops_status valid = ops_validate_example(request);
    if (!valid) return {false, 0, valid.message};
    const ggml_type type = request.srcs[0]->type;
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16;
}

static const ops_kernel_entry CPU_KERNELS[] = {
    make_ops_kernel<ops_cpu_op_example>(
        GGML_OP_OPS_VIRT_EXAMPLE, "cpu.example", supports_example, 100),
};
```

Kernel names are stable diagnostic identifiers. Priority selects between
compatible implementations; probes must not benchmark or inspect product names.
Registration matches `backend_name_prefix` such as `CPU`, `CUDA`, or `SYCL`;
do not register the same prefix twice.

## 6. Quantized storage

If the op accepts weights: define the semantic weight layout; call
`ops_describe_quantization` once outside hot loops; enforce row block alignment
in the contract/probe; decode only the tiles/blocks needed; accumulate in F32
unless a documented policy says otherwise; add converter and NN
`Parameter::Usage` support for a new parameter family. Support means direct
execution from packed storage — expanding all weights is not support.

## 7. Expose through NN

Model code should not include backend kernel headers. Add a `nn::functional`
overload returning `tensor::Tensor`:

```cpp
tensor::Tensor example(const tensor::Tensor& x, ...) {
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* out = ggml_ops_example(ctx.native_handle(), x.raw(), ..., ctx.backend());
    if (!out) throw std::runtime_error("nn::F::example returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out);
}
```

When state is involved add an `nn::Module` layer. NN owns argument defaults and
model-facing layout; Ops remains the semantic/backend boundary.

## 8. Test and validate

A new operator test must:

- load dynamic backends, initialize linked Forge libraries, acquire the hook;
- require at least one device and enumerate CPU/CUDA/SYCL without model-name
  matching;
- cover every promised dtype and quantized type;
- cover tiny, odd, boundary, multi-tile, batched, grouped, and non-default
  parameter cases;
- compare against an independent host reference or trusted composition;
- synchronize before timing; separate tolerances by dtype, not device model;
- compare fused performance against the previous composition.

Register the test in `tests/ops/CMakeLists.txt` under `_ops_simple_tests` (or
append custom targets to `_ops_dev_targets` for `forge-ops-dev`).

```powershell
cmake --preset x64-windows-cuda-sycl-cpu-dl-release-f16
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev --target test_<op> -j 32
ctest --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev -R ops.test_<op> --output-on-failure
ctest --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev --output-on-failure
git diff --check
```

Changing a public Ops header rebuilds many dependents; changing one CUDA/SYCL
source should rebuild only that smaller Forge backend library. Run an
end-to-end provider test when the op is on a real inference path.

## Completion checklist

- Semantics and layout are written before kernel code.
- Encoded parameters are fixed-width and at most 64 bytes.
- Every backend uses the same contract and validates its output.
- Unsupported cases are explicit; there is no silent CPU transfer.
- Fallback semantics and workspace cost are acceptable.
- Quantized weights remain packed; kernels submit asynchronously.
- Routing contains no concrete device model checks.
- CPU/CUDA/SYCL correctness and performance are measured.
- NN wrappers and English/Chinese documents are updated.
