# NN 公共接口参考

包含 `nn/nn.h` 可以使用完整接口，也可以单独包含 `include/nn/` 下的头文件以缩小依赖。
`nn::F` 是 `nn::functional` 的别名。

NN 的构建函数接收并返回 `tensor::Tensor`，所属 `tensor::Context` 从操作数中隐式获得。
形状使用逻辑 PyTorch 顺序（见 [tensor/README.md](../tensor/README.md)）。构建函数只创建
计算图节点；直到 `runtime::Executor::build(...)` 返回 `Graph` 并调用 `Graph::run()` 才执行。

## Module

`nn::Module` 是空基类（没有虚函数、没有数据成员）。模块实现
`forward(...) -> tensor::Tensor`，`operator()` 转发到它。以下类型的字段会被自动发现：

- `nn::Parameter`；
- `nn::Module` 子类；
- `std::optional`、`std::unique_ptr`、`std::shared_ptr`；
- `std::vector`、`std::array` 以及以 `std::string` 为键的 map。

聚合模块无需宏。带自定义构造函数的类用 `NN_MODULE(field1, field2, ...)` 暴露字段。
以 `.` 连接的字段名是规范参数路径（例如 `layers.0.attn.q_proj.weight`）。

常用成员：

| 接口 | 用途 |
| --- | --- |
| `for_each_parameter`、`find_parameter`、`parameter_count` | 按路径遍历或查找参数。 |
| `for_each_module`、`apply`、`for_each_buffer`、`find_buffer` | 遍历模块树和非参数 buffer。 |
| `schema()` | 返回描述所有参数的 `io::ModelSchema`。 |
| `to(backend)`、`set_backend`、`backend`、`resolve_backend(ctx)` | 传播或读取模块 backend。 |
| `state_dict()`、`attach_state_dict(state)` | 已加载权重的所有权状态（`std::shared_ptr<const io::StateDict>`）。 |
| `register_parameter`、`register_module`、`register_buffer` | 注册不在反射字段列表中的成员。 |

模块不可拷贝、可移动；已注册字段的地址必须保持稳定。

## Parameter

`nn::Parameter` 把 presence、逻辑形状、用途和敏感度与实际绑定张量分开描述。

```cpp
nn::Parameter weight = nn::Parameter::required(
    tensor::Shape{768, 768}, nn::Parameter::Usage::linear_weight);
nn::Parameter bias = nn::Parameter::optional(
    std::nullopt, nn::Parameter::Usage::bias);
```

- `required(shape, usage, sensitivity)` / `optional(...)`；
- `spec()`、`is_bound()`、`is_required()`、`is_tied()`、`sensitivity()`；
- `bind(ggml_tensor*)`、`bind(const tensor::Tensor&)`、`bind(tensor, shape, layout, owner)`；
- `tensor()`（解析 tied 参数）、`local_tensor()`、`clear()`；
- `tie(other)`、`resolve_tie()`；
- `logical_shape()`、`layout()`、`storage_type()`、`storage_capability()`、`supports_direct_storage(type)`。

`Parameter::Usage` 即 `ggml_ops_ext::ops_parameter_usage`：`generic`、`opaque_storage`、
`linear_weight`、`embedding_weight`、`conv1d_weight`、`conv2d_weight`、
`conv_transpose1d_weight`、`conv_transpose2d_weight`、`conv3d_weight`、
`conv_transpose3d_weight`、`bias`、`norm_affine`、`scalar`、`relative_position`、
`lookup_table`。它决定 loader 校验以及可接受的存储类型/布局，见
[quantization.md](quantization.md)。

## 容器

- `nn::Sequential`：`add<T>(name, args...)`、`emplace_back<T>(args...)`，或
  `add(name, std::function<tensor::Tensor(tensor::Tensor)>)`；`forward` 依次传递张量。
  另有 `size()`、`empty()`、`clear()`。
- `nn::ModuleDict<T>`：`emplace(name, args...)`、`at(name)`、`contains(name)`、`size()`、
  `empty()`、`clear()`。名称作为路径段。
- 反射支持 `std::vector<Block>` 字段，下标成为路径段（`layers.0.attn`）。

## Functional API（`nn::functional` / `nn::F`）

| 头文件 | 函数 |
| --- | --- |
| `functional/linear.h` | `linear` |
| `functional/activation.h` | `mish`、`gated_tanh_sigmoid`、`alias_free_activation1d`、`swiglu`、`geglu`、`reglu` |
| `functional/attention.h` | `attention`、`causal_mask` |
| `functional/convolution.h` | `conv1d`、`conv_transpose1d`、`conv2d` |
| `functional/normalization.h` | `layer_norm`、`rms_norm`、`group_norm`、`l2_normalize` |
| `functional/pooling.h` | 1D–3D max/avg pool、1D–3D adaptive max/avg pool |
| `functional/padding.h` | `pad1d`、`pad2d`、`pad3d` |
| `functional/interpolation.h` | `resize1d/2d/3d`、`interpolate_nearest`、`interpolate_linear`、`interpolate_nearest_2x` |
| `functional/elementwise.h` | `add_scalar` |
| `functional/positional.h` | `sinusoidal_position_embedding` |

构建函数会校验输入，形状或 context 非法时抛出异常。完整签名与配置结构体
（`ops_conv_nd_config`、`ops_pool_nd_config` 等）见各头文件与 `include/ops/contracts/`。

## Layers

- Linear、Embedding。
- Conv1d、ConvTranspose1d、CausalConv1d、CausalConvTranspose1d、Conv2d、
  ConvTranspose2d、Conv3d、ConvTranspose3d。
- LayerNorm、RMSNorm、GroupNorm、InstanceNorm、AdaLN、AdaLayerNormZero、
  LayerScale、AdaIN1d。
- SiLU、GELU、ReLU、Mish、Snake、SnakeBeta、PReLU、GLU。
- FeedForward、SwiGLU。
- MultiHeadAttention、KVHeadAttention。
- TransformerEncoderLayer、TransformerDecoderLayer、DiTBlock、
  TransformerEncoder、TransformerDecoder。
- GRUCell、GRU、LSTM、BiLSTM。

层字段公开架构配置；部分构造函数接收选项结构体（如 `nn::LayerNormOptions`、
`nn::GroupNormOptions`）。

## KV cache

`nn::KVCache::allocate(backend, head_dim, max_len, n_heads, n_layers,
KVCacheConfig{key_type, value_type})` 在 backend 上分配 K/V 张量。`head_dim` 满足格式
block size 时支持 F32、F16、Q8_0、Q4_0。`prefill_attention(layer, q, new_k, new_v,
scale, mask)` 与 `decode_attention(layer, q, new_k, new_v, position, valid_length,
scale, mask)` 为指定 layer 构建缓存更新与 attention 节点。KV cache 与 backend 必须比
引用它们的计算图活得更久。

## Diffusion 辅助函数

`nn::diffusion`（主机侧，不构图）：`sinusoidal_timestep_embedding`、
`make_linear_schedule`、`apply_cfg`、`euler_step`、`midpoint_integrate`、`heun_integrate`。

## Schema 与加载

`module.schema()` 返回 `io::ModelSchema`；`io::load_into(module, source, backend)` 校验并
绑定权重。详见 [runtime/README.md](../runtime/README.md)。

## 失败与生命周期

- 误用（形状/context 不匹配、非法 axis、缺少输入）会抛出 `std::invalid_argument`、
  `std::logic_error`、`std::out_of_range` 或 `std::runtime_error`。
- `tensor::Context` 必须比由它创建的张量活得久；backend 比 context/executor 活得久；
  `StateDict` 和 `KVCache` 比引用它们的计算图活得久。
- NN 不会静默把不支持的操作退到 CPU。
