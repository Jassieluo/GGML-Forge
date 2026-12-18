# 扩展 NN

## 代码放在哪里

| 需求 | 位置 |
| --- | --- |
| 由 tensor/ops/GGML 调用组成的无状态组合 | `include/nn/functional/`、`src/nn/functional/` |
| 带参数或子模块的可复用对象 | `include/nn/layers/`、`src/nn/layers/` |
| 可复用的可变执行状态 | `include/nn/cache/` 或专门的 runtime 对象 |
| 新的张量级操作 | `include/tensor/tensor.h`、`src/tensor/tensor.cpp` |
| 新的融合语义或后端 kernel | 先扩展 Ops，再通过 NN 暴露 |
| 模型制品解析、schema、权重绑定 | `include/io/`、`src/io/` |
| 模型版本、provider、tokenizer、pipeline 策略 | provider，而非 NN |

不要仅仅为了让名字像 PyTorch 就新增 Forge 虚拟算子；一个小的 `nn::functional`
包装即可。Embedding 就是保留原生 GET_ROWS kernel 的公开 NN 包装示例。

## 新增 functional 构建函数

1. 在 `include/nn/functional/` 对应头文件中声明
   `tensor::Tensor name(const tensor::Tensor&, ...)`。
2. 在 `src/nn/functional/` 中实现。
3. 用 `tensor::require_context(x)`（或 `tensor::require_same_context(a, b, ...)`）
   取得 context；把 `ctx.native_handle()`、`ctx.backend()`、`ctx.compute_policy()`
   传给底层构建器。
4. 校验形状；误用时抛出清晰的 `std::invalid_argument`。
5. 用 `tensor::Tensor::from_ggml(ctx, raw[, shape])` 返回：不传 shape 时按 GGML
   节点推断逻辑形状；传 shape 时元素数必须一致。
6. 新源文件加入 `src/nn/CMakeLists.txt`；通用接口从 `include/nn/nn.h` 导出。
7. 在 `tests/nn/` 增加测试。

```cpp
// include/nn/functional/example.h
namespace nn::functional {
tensor::Tensor example(const tensor::Tensor& x);
}

// src/nn/functional/example.cpp
#include "nn/functional/example.h"

namespace nn::functional {
tensor::Tensor example(const tensor::Tensor& x) {
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* out = ggml_sqr(ctx.native_handle(), x.raw());
    return tensor::Tensor::from_ggml(ctx, out);
}
}
```

需要 backend 或 policy 的原始辅助函数放在 `detail` 命名空间（例如
`nn::functional::detail::linear`）；模型代码只应调用公开的 `tensor::Tensor`
重载。后端 kernel 细节、stream 和 device 名称判断不属于 NN。

## 新增有状态层

继承 `nn::Module`，把参数和子模块暴露为字段，并通过 functional 构建器实现
`forward`。聚合模块无需宏；带自定义构造函数的类使用 `NN_MODULE(...)`。

```cpp
class AffineActivation final : public nn::Module {
public:
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::linear_weight);
    nn::Parameter bias = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::bias);

    NN_MODULE(weight, bias)

    tensor::Tensor forward(const tensor::Tensor& x) {
        tensor::Context& ctx = tensor::require_context(x);
        ggml_tensor* out = functional::detail::linear(
            ctx.native_handle(), x.raw(), weight.tensor(), bias.local_tensor(),
            resolve_backend(ctx), ctx.compute_policy());
        if (!out) throw std::runtime_error("AffineActivation::forward returned nullptr");
        return tensor::Tensor::from_ggml(ctx, out, x.shape());
    }
};
```

规则：

- 字段名构成规范参数路径（`layers.0.attn.q_proj.weight`），必须与转换器和 GGUF
  张量名一致。
- 可选参数用 `local_tensor()`；`tensor()` 用于解析 required/tied 参数，未绑定时抛错。
- 选择最具体的 `Parameter::Usage`；不要为了绕过 loader 校验把卷积或 embedding
  权重标成 `generic`。
- 字段可以是 `nn::Parameter`、子 `nn::Module`、`std::optional`、
  `unique_ptr`/`shared_ptr`、`std::vector`、`std::array` 或字符串键 map。
- 模块不可拷贝、可移动；不要让容器移动已注册字段而改变其地址。
- `forward` 只构建图节点。持久可变缓冲属于 runtime 对象（如 `nn::KVCache`），
  不要放进 context 或全局变量。

## 动态模块结构

`nn::Sequential` 串联步骤（`add<T>(name, args...)`、`emplace_back<T>(args...)`，
或 `std::function<tensor::Tensor(tensor::Tensor)>`）。`nn::ModuleDict<T>` 保存
命名变体（`emplace(name, args...)`、`at(name)`）。`std::vector<Block>` 字段会被
反射遍历，下标成为路径（`layers.0.*`）。在加载权重前构造最终模块树。

## 参数存储策略

存储能力由 `include/ops/contracts/quantization.h` 中的 `ops_parameter_usage` 与
`ops_storage_capability` 定义。新增参数族时：

1. 增加语义化的 usage 值；不要按张量名区分策略。
2. 定义可接受的直接存储类型和量化布局。
3. 在 NN 层设置 usage。
4. 让转换器输出满足策略的 storage shape、logical shape 与 layout 元数据。
5. 为接受和拒绝的制品增加严格 loader 测试。

loader 不会反量化或猜测布局：不支持的存储类型必须由转换或后端 kernel 解决。

## 自定义模型源

权重不是 GGUF 时实现 `io::Source`：稳定的 `TensorInfo`、唯一查找名、精确字节数
和有边界的 `read`。格式/版本策略留在 provider 或转换器；`io::load_into` 只看到
通用张量源。详见 [runtime/README.md](../runtime/README.md)。

## 测试与评审清单

至少覆盖：规范参数路径与 `ModelSchema`；required、optional、tied、缺失、多余和
重复参数；逻辑/存储形状与布局校验；与主机参考结果的对比；各 CPU/CUDA/SYCL
路径；借用/复制输入的生命周期。

- 代码放在 NN 而不是 provider 或 backend，是否有具体理由？
- 参数路径是否稳定并与转换器兼容？
- 逻辑形状和存储布局是否保持分离？
- 错误是否明确？不支持的情况是否被拒绝而不是静默退回 CPU？
- 模型与 functional 代码中是否没有 backend/device 名称分支？

NN 改动可构建对应测试目标，例如：

```powershell
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16 --target test_nn_blocks
ctest --test-dir build-x64-windows-cuda-sycl-cpu-dl-release-f16 -R "^nn\\." --output-on-failure
```

修改真实模型使用的层后，再跑一次端到端 provider 测试。
