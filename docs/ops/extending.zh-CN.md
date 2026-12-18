# 扩展 Forge Ops

## 先判断是否真的需要新 Forge 算子

至少满足以下一项时才新增 Forge 虚拟算子：

- GGML 没有等价语义；
- 可以融合多个节点，消除大中间张量或多次 kernel launch；
- 推理需要 GGML 无法表达的直接量化路径；
- 常用操作需要统一的 CPU/CUDA/SYCL 行为和 shape 规则；
- 否则模型代码中会出现 backend 分支。

不能仅仅为了让名字像 PyTorch，就给成熟的 GGML 原生算子增加虚拟 op；此时通过
`nn::functional` 暴露即可。Embedding 是保留原生 GET_ROWS kernel 的 Forge 公开语义包装。

## 涉及的文件

```text
include/ops/contracts/<op>.h          语义契约
include/ops/virtual_ops.h             虚拟 op id 枚举与节点辅助
include/ops/validation.h              契约验证路由
include/ops/params.h                  节点参数结构与提取器
include/ops/kernel.h                  kernel 注册、probe、分发、hook 生命周期
include/ops/builders.h                公开 ggml_ops_* 构图函数声明
include/ops/ops.h                     umbrella 头文件（包含以上全部）
src/ops/core_ops/ops_<op>.cpp         公开构图函数与 fallback
src/ops/ops-cpu/<op>.cpp              CPU kernel
src/ops/ops-cuda/<op>.cu              CUDA kernel
src/ops/ops-sycl/<op>.cpp             SYCL kernel
src/ops/ops-*/ops_*.{cpp,cu}          声明、probe、registry entry
src/ops/ops-*/CMakeLists.txt           backend 源文件列表
src/ops/CMakeLists.txt                 core wrapper 源文件
tests/ops/<domain>/test_<op>.cpp     参考实现与后端测试
tests/ops/CMakeLists.txt              测试注册
include/nn/functional/...              可选 NN 接口
docs/ops/api*.md                       中英文 API 更新
```

算子可以有意使用原生 GGML 或只支持部分后端，但这种决定和 fallback 行为必须明确
并经过测试。

## 1. 定义语义与参数编码

Contract 是以下规则的唯一来源：输入顺序与 optional 输入、逻辑布局、输出 shape
推导、共享的 dtype/量化存储规则、公开 config 验证、`op_params` 编解码、输出验证。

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
    // 解码参数，校验源张量 shape/type；request.output 非空时也校验输出。
    return ops_status::ok();
}

} // namespace ggml_ops_ext
```

GGML 为 `op_params` 保留 64 字节：不能存放指针、host 对象、`size_t` 或依赖 ABI 的
结构。使用定宽字段和 `memcpy` 传递位模式；缩窄前检查溢出。各 backend 必须调用同一
契约：CUDA 或 SYCL kernel 不能接受 CPU 拒绝的形状，也不能自行解释 axis/padding 顺序。

## 2. 保留虚拟算子 ID

在 `ops_virt_op_type` 中 `GGML_OP_OPS_VIRT_COUNT` 之前增加一个值。虚拟 ID 从 2000
开始。该枚举跨共享库边界，修改后必须重建所有 Forge Ops backend。在
`ops_validate_request_contract` 中加入验证分支，或像 ConvND、PoolND、PadND、ResizeND
那样使用专用 probe。

## 3. 实现公开构图函数

core wrapper 验证输入/config、探测所选 backend、创建输出 shape、保存编码参数并
确定 fallback 策略。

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

    // 有语义等价的 GGML 组合时返回它；否则返回 nullptr。
    // 绝不把算子静默移到 CPU。
    return nullptr;
}
```

fallback 顺序属于这里，而不是模型代码。fallback 必须保持 shape、dtype、masking、
mutation 和 dependency 语义，也不能为了不返回 `nullptr` 而制造过大的 workspace。

## 4. 实现 backend kernel

便捷形式是布尔入口，由 `make_ops_kernel` 适配：

```cpp
bool ops_cpu_op_example(ggml_backend_t backend, ggml_tensor* node) {
    if (!node) return false;
    ops_request request{
        ggml_backend_get_device(backend),
        GGML_OP_OPS_VIRT_EXAMPLE,
        node->src, 1, node->op_params, sizeof(node->op_params), node};
    if (!ops_validate_example(request)) return false;
    // 执行。
    return true;
}
```

需要更丰富错误或 `ops_execution_context` 资源时，直接实现返回 `ops_status` 的
`ops_kernel_execute_t`。

- **CPU**：用 `ggml_ops_ext::cpu::backend_thread_count(backend)` 读取线程数（不用
  进程级设置）；并行化外层独立工作；每个 worker/tile 的临时存储有界；dtype 和
  量化分支放在热循环外；不要展开完整量化权重。
- **CUDA**：从 `ops_cuda_common.cuh` 获取 device/stream；launch 前设置 device；
  用 stream 有序的临时分配；报告 launch 错误但不在 op 内
  `cudaDeviceSynchronize`；按能力路由，不检查产品名或 PCI ID。
- **SYCL**：通过 `ops_sycl.h` bridge 获取 queue；异步提交；local memory/work-group
  大小受目标架构保证；探测 subgroup 假设；Forge kernel 留在 `ggml_ops_ext_sycl`，
  不要修改上游 GGML。

所有 backend 都必须支持跨 tile 边界的非平凡长度，并精确实现边界语义。

## 5. 增加 probe 与注册项

每个 backend 文件（`ops_cpu.cpp`、`ops_cuda.cu`、`ops_sycl.cpp`）需要：入口声明、
probe（或共享 contract probe）、具名 kernel 表项，以及该 backend CMake 列表中的源文件。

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

kernel 名是稳定的诊断标识。priority 在多个兼容实现间选择；probe 不应做基准测试
或检查产品名。注册按 `backend_name_prefix`（如 `CPU`、`CUDA`、`SYCL`）匹配，同一
前缀不能注册两次。

## 6. 量化存储

如果算子接受权重：定义语义权重布局；在热循环外调用一次
`ops_describe_quantization`；在 contract/probe 中强制行 block 对齐；只解码当前工作
需要的 tile/block；除非有明确策略，否则用 F32 累加；新的参数族还需要转换器与 NN
`Parameter::Usage` 支持。“支持量化”指直接消费打包存储，展开全部权重不算支持。

## 7. 通过 NN 暴露

模型代码不应包含 backend kernel 头文件。增加返回 `tensor::Tensor` 的
`nn::functional` 重载：

```cpp
tensor::Tensor example(const tensor::Tensor& x, ...) {
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* out = ggml_ops_example(ctx.native_handle(), x.raw(), ..., ctx.backend());
    if (!out) throw std::runtime_error("nn::F::example returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out);
}
```

涉及状态时再增加 `nn::Module` 层。NN 负责方便的默认参数与模型侧布局；Ops 仍是
语义/backend 边界。

## 8. 测试与验证

新算子测试必须：

- 在动态 backend 构建中加载 backend，初始化已链接的 Forge 库并 acquire hook；
- 要求至少存在一个设备，枚举 CPU/CUDA/SYCL，不匹配具体型号；
- 覆盖所有承诺的 dtype 与量化类型；
- 覆盖极小、奇数、边界、多 tile、batch、group 与非默认参数；
- 与独立 host 参考或可信组合比较；
- 计时前同步；按 dtype 而不是设备型号区分容差；
- 对比融合前后的性能并拒绝明显回退。

在 `tests/ops/CMakeLists.txt` 的 `_ops_simple_tests` 注册测试（或向
`_ops_dev_targets` 追加自定义目标以进入 `forge-ops-dev`）。

```powershell
cmake --preset x64-windows-cuda-sycl-cpu-dl-release-f16
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev --target test_<op> -j 32
ctest --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev -R ops.test_<op> --output-on-failure
ctest --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev --output-on-failure
git diff --check
```

修改公开 Ops 头文件会重编大量依赖；只改一个 CUDA/SYCL 源文件应只重编对应的小型
Forge backend 库。算子位于真实推理路径时，再运行端到端 provider 测试。

## 完成清单

- 语义与布局先于 kernel 代码写清楚。
- 编码参数定宽且不超过 64 字节。
- 所有 backend 使用同一 contract 并校验输出。
- 不支持的情况显式失败，没有静默 CPU 转移。
- fallback 语义与 workspace 成本可接受。
- 量化权重保持打包；kernel 异步提交。
- 路由不含具体设备型号检查。
- CPU/CUDA/SYCL 的正确性与性能均已测量。
- NN 包装与中英文文档已更新。
