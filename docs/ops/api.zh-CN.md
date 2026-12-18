# Ops 公共接口参考

## 架构边界

Forge Ops 分为四层：

```text
public ggml_ops_* wrapper
        -> semantic contract and encoded parameters
        -> virtual GGML node and capability probe
        -> CPU / CUDA / SYCL registered kernel
```

公开 API 拆分为 `include/ops/` 下的几个聚焦头文件：`builders.h`（`ggml_ops_*`
构图函数）、`kernel.h`（kernel 注册、probe、分发与 hook 生命周期）、
`virtual_ops.h`（虚拟 op id 与节点辅助）、`validation.h`（backend probe 用的
契约校验路由）、`params.h`（节点参数结构与 `ops_extract_*` 访问器）、`types.h`
（共享 request/status 类型）。`ops.h` 是包含以上全部内容的 umbrella 头文件。
契约在 `include/ops/contracts/`，kernel 在 `src/ops/ops-cpu`、`ops-cuda`、
`ops-sycl`。

MatMul/Linear、RoPE、普通 Softmax、逐元素运算等成熟原语仍优先使用原生 GGML。
Forge Ops 负责缺失语义、融合操作、量化直算 kernel，以及原生组合会产生不可接受
中间内存的场景。

hook 的 acquire/release 生命周期与示例见 [usage.md](usage.md)：应在 acquire hook
前注册 backend kernel；不存在自动 CPU 回退。

## 能力与分发 API

| API | 含义 |
| --- | --- |
| `ggml_ops_backend_supports_op` | 构图期查询：源张量 + 可选编码参数。 |
| `probe_ops_kernel(device, ...)` | 无需 backend 实例，查询具体设备。 |
| `probe_ops_kernel(ops_request)` | 完整探测：可校验输出张量并报告 workspace 字节数/原因。 |
| `register_ops_backend` | 冷路径注册 backend 前缀与 kernel 表。 |
| `execute_ops_kernel` | 在 backend 上执行单个虚拟节点（通常由 bridge hook 调用）。 |
| `ops_new_virtual_node` | 通过语义与能力检查后创建虚拟节点。 |
| `ops_backend_graph_compute` | 带 Forge lane 串行化的整图执行。 |

`ops_request` 携带 device、op id、源张量、编码参数和可选输出张量。无输出的探测只
校验构图期已知信息；执行期探测还要校验输出形状与 dtype。`ops_probe_result` 包含
`supported`、可选 `workspace_bytes` 与诊断 `reason`。分发选择优先级最高的兼容 kernel。

## 公开算子清单

Forge 提供 53 个 `ggml_ops_*` 构图函数（外加上面的能力查询）。

### 索引

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_embedding` | 共享 2D embedding 表，最多三维 I32 索引；返回 `[embedding_width, ...index_shape]`。使用原生 GGML GET_ROWS，支持浮点或兼容量化行。 |

### Attention、cache、采样

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_attention` | 统一 MHA/GQA attention，可选 bias、weights 输出、sliding window、运行期 valid length 与 dependency。 |
| `ggml_ops_kv_cache_update` | 原地逻辑 K/V cache 更新，支持 F32/F16/Q4_0/Q8_0。 |
| `ggml_ops_relative_pe_keys` / `ggml_ops_relative_pe_values` | 相对位置 key score / value 贡献。 |
| `ggml_ops_sample_dist` | 对单行 logits 融合 temperature softmax + top-k/top-p 采样（host 提供 uniform，返回 I32 `[1]`）。 |
| `ggml_ops_pos_encoding` | 加上正弦位置编码，支持运行期 offset。 |

Attention 按能力路由：原生 GGML FlashAttention → Forge streaming/fused attention →
原生 MatMul/Softmax 组合。只有语义匹配时才使用 FlashAttention（通用 per-head bias、
请求 weights、运行期 valid length 或 cache dependency 需要 Forge 路径）。路由不检查
GPU 型号。

### 卷积

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_conv_1d`、`ggml_ops_conv_transpose_1d` | 1D grouped/depthwise 卷积与转置。 |
| `ggml_ops_conv_2d`、`ggml_ops_conv_transpose_2d` | 2D 直接卷积，逐轴几何与转置 output padding。 |
| `ggml_ops_conv_3d`、`ggml_ops_conv_transpose_3d` | 打包 3D 卷积，逻辑 W/H/D 由 config 携带。 |

ConvND 支持 stride、非对称 padding、dilation、groups、bias、channel-row 与
flattened-row 权重布局，以及后端支持的直接量化存储。Conv2D 使用 `[W,H,C,N]`；
打包 Conv3D 使用 `[W*H*D,C,N]`（GGML 只有四个物理维度）。

### 池化、padding、resize

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_pool_1d/2d/3d` | Max 或 average pool；kernel、stride、dilation、非对称 padding、ceil mode、average padding 策略。 |
| `ggml_ops_adaptive_pool_1d/2d/3d` | 到指定输出尺寸的 adaptive max/avg pool（PyTorch 的不均匀窗口语义）。 |
| `ggml_ops_pad_1d/2d/3d` | constant、reflect、replicate、circular padding。 |
| `ggml_ops_resize_1d/2d/3d` | nearest 或 N-linear resize，支持 `align_corners`。 |

这些 kernel 直接映射输出坐标，不分配 im2col 或索引/权重 workspace。3D 变体沿用与
Conv3D 相同的打包空间约定。

### 归一化

| 函数 | 实现 |
| --- | --- |
| `ggml_ops_layer_norm`、`ggml_ops_instance_norm` | Forge 融合 CPU/CUDA/SYCL kernel。 |
| `ggml_ops_ada_ln` | Forge kernel，可回退到原生 GGML 组合。 |
| `ggml_ops_fused_norm_act` | LayerNorm + 可选 residual + 激活（SiLU/GELU/ReLU/identity）融合为一个节点。 |
| `ggml_ops_rms_norm` | 原生 GGML RMSNorm + 可选 affine 乘法。 |
| `ggml_ops_group_norm` | 原生 GGML GroupNorm + 可选 affine。 |
| `ggml_ops_l2_normalize` | 按 axis 的原生 GGML 组合。 |

### 激活与融合块

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_mish`、`ggml_ops_double_swish` | 激活函数。 |
| `ggml_ops_glu` | Sigmoid GLU，可组合回退。 |
| `ggml_ops_gated_activation` | 指定 axis 上的 SwiGLU、GeGLU、ReGLU 或 identity gate。 |
| `ggml_ops_gated_tanh_sigmoid` | 融合 tanh/sigmoid gating。 |
| `ggml_ops_snake`、`ggml_ops_snake_beta` | 周期性音频激活。 |
| `ggml_ops_alias_free_activation` | 融合 depthwise 2x up-filter、SnakeBeta、2x down-filter。 |

### 频谱、序列、循环

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_stft`、`ggml_ops_istft` | F32 `[samples, batch]` 的窗口实 STFT/iSTFT；复数谱用两个 F32 平面（`[bins, frames, 2, batch]`）；不做隐式 center padding；iSTFT 做 NOLA 归一化。 |
| `ggml_ops_fft` | 沿 dim 0 的批量 1D 复数 FFT；inverse 含 `1/n` 缩放。 |
| `ggml_ops_complex_abs` | 复平面张量的幅度（`squared` 时为功率）。 |
| `ggml_ops_length_regulate` | 按 I32 duration 重复每帧的时长展开。 |
| `ggml_ops_gru`、`ggml_ops_lstm` | 序列级融合循环单元；一个节点跑完整序列，门顺序与 `torch.nn.GRU` / `torch.nn.LSTM` 一致。 |

### 归约、比较、选择

| 函数 | 语义 |
| --- | --- |
| `ggml_ops_reduce_nd` | 通过 axis mask 做任意轴 sum/mean/max/min/product/variance/std/logsumexp。 |
| `ggml_ops_arg_reduce_nd` | 任意轴 argmax/argmin。 |
| `ggml_ops_compare` | 同形状比较，返回 I32（`equal`、`not_equal`、`less`、`less_equal`、`greater`、`greater_equal`）。 |
| `ggml_ops_logical` | I32 张量的 and/or/xor/not。 |
| `ggml_ops_where` | 按 I32 condition 在两个同形状张量中选择。 |
| `ggml_ops_grid_sample_2d` | 2D grid sampling：nearest/bilinear、zeros/border/reflection padding、`align_corners`。 |

## 配置契约

公开几何结构体位于契约头文件：

- `ops_conv_nd_config`；
- `ops_pool_nd_config`、`ops_adaptive_pool_nd_config`；
- `ops_pad_nd_config`；
- `ops_resize_nd_config`；
- `ops_reduce_nd_config`、`ops_arg_reduce_nd_config`；
- `ops_grid_sample_2d_config`。

公开 config 使用可读的 32 位字段。包装层验证并编码成紧凑参数结构体，存入
`ggml_tensor::op_params`；编码结构体必须满足 GGML 的 64 字节上限。backend kernel
解码同一结构体，不能重新解释公开 config 或独立推断几何。

## 类型与量化

`ops_quantization_desc` 分离 storage、compute、accumulation 类型、block size、
量化方案、axis 与权重布局。用 `ops_describe_quantization`，不要按张量名分支。

具体支持范围按 backend 与算子而不同，能力探测是权威。主要策略：激活为 F32/F16
（部分 CPU/CUDA 路径支持 BF16）；归一化与累加敏感归约使用 F32 累加；Conv/
ConvTranspose 直接消费受支持的低位权重，不展开完整 F16/F32 副本；量化行必须满足
GGML block size；不支持的存储显式失败，不静默转换或搬到 CPU。

详见 [runtime.md](runtime.md) 与 [NN quantization](../nn/quantization.md)。

## 返回值与错误

输入/配置无效，或所选 backend 没有兼容直算 kernel 且没有语义回退时，公开构图函数
返回 `nullptr`。调用方在展开计算图前必须检查。

kernel 执行使用 `ops_status`：`success`、`not_handled`、`invalid_request`、
`unsupported`、`execution_failed`。

backend kernel 向 backend stream/queue 异步提交，避免不必要的设备级等待；同步属于
计算图、传输或应用边界。
