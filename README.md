# Fake Quantization Operations

支持 MXFP、HiFP 等格式的量化算子库，提供 CPU、GPU 和 NPU 实现。MXFP4 B32 训练支持伪量化和 SM120 上的真实 FP4 矩阵乘法。

## MXFP4 QAT policies

Use `from quant.qat import ...` in this checkout or `from fake_quant_ops.quant.qat import ...` in a parent project. Initialize the submodule with `git submodule update --init fake_quant_ops`.

`mxfp4_policy(method)` and `quant: {format: mxfp4, block_size: 32, method: das-opt}` select the same per-GEMM policy for Half-S and LightX2V. Choose one method or specify the individual GEMM roles.

| Method | FWD / DGRAD | WGRAD |
| --- | --- | --- |
| `ocp` | floor | floor |
| `das` | das | das |
| `das-opt` | das-opt | das-opt |
| `mse` | naive | naive |
| `uos` | floor | uos + uos_rne |
| `ef-uos` | floor | uos + ef_uos |

`QATLinear` quantizes both GEMM operands. Half-S Dolma uses `quantize_mxfp4_activation(x, scale_rule="das-opt")` on projection inputs and their gradients. Set `backward_quantize=False` for an identity gradient. The activation path keeps the original Linear weights and supports legacy B16 groups.

### Packed MXFP4 training

`QATLinear` and `replace_blocks_linear` use `backend: fake` (QDQ) by default. To use the packed backend in LightX2V, set the following fields in the existing training config.

```yaml
quant:
  format: mxfp4
  backend: real
  block_size: 32
  fwd: {scale_rule: das-opt}
  dgrad: {scale_rule: das-opt}
  wgrad: {scale_rule: das-opt}
```

Half-S OLMo builds its projection policy in `halfs_fake`. Use the shared library's backend override for that entry point. Half-S reserves `halfs_real` for FP8.

```bash
NPROC_PER_NODE=2 FAKE_QUANT_OPS_MXFP4_BACKEND=real bash examples/OLMo/scripts/run_halfs_fake.sh 1B das-opt
```

An explicit `backend` takes precedence. Set the same override on resume when using an environment-selected backend. The real path supports `floor` (OCP), `das`, `das-opt` and `naive` (MSE), nearest rounding, raw backward operands, and uncentered B32 blocks without transforms. Use BF16 compute or BF16 autocast on SM120. Each enabled GEMM consumes packed E2M1 and interleaved E8M0 scales. Bias is added after BF16 output rounding.

For a matched accumulation check, set `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False` in both benchmark processes. BF16 GEMM can otherwise round partial sums on long contraction axes. The library leaves that process-wide PyTorch setting to the caller.

The first real forward builds the [Half-S kernels](quant/ops/halfs/) with nvcc and CUTLASS. The tested stack is PyTorch 2.11, CUDA 12.8 and CUTLASS 4.8.0 on RTX 5090. Set `CUTLASS_PATH` to the checkout containing `include/cutlass/version.h` if CUTLASS is outside the parent project's sibling `cutlass/` directory. Ranks sharing the same PyTorch extension cache compile each library once. Set `TORCH_EXTENSIONS_DIR` to choose the cache location.

Run the QDQ and packed operator checks from the root of this repository.

```bash
python -m unittest -v quant.test_qat quant.ops.test_mxfp4_das quant.ops.test_mxfp4_real
```

The SM120 GEMM and packing layout are adapted from [fouroversix](https://github.com/mit-han-lab/fouroversix/tree/dadfad6901d473a734fe71e0b082e70ee993e23a). Scale selection and midpoint rounding follow the shared QDQ implementation.

### Scale rules

`quant.qat.QATLinear` accepts per-GEMM policies. The default `scale_rule="floor"` and `rounding="nearest"` retain the existing OCP E2M1 B32/E8M0 fake-quant path and its project rounding and exponent bounds. These are BF16/FP16/FP32 fake-quant tensors used by the caller's GEMM, not packed FP4 operands.

For MXFP4 B32 nearest rounding without a transform, `scale_rule="das"` and `scale_rule="naive"` compare the OCP floor scale `s` with `2s` and keep `s` on ties. DAS uses the analytic block error difference to select a scale before encoding. The direct MSE baseline (`naive`) reconstructs both candidates and compares their errors in FP64. The separate `mse_search` policy considers three scales (`s`, `s/2`, `2s`).

Set `scale_rule="das-opt"` independently for FWD, DGRAD or WGRAD to minimize block MSE over the legal scales in `s/2`, `s` and `2s`. Use MXFP4 B32, nearest rounding and `transform="none"`. The rule prefers `s` on ties. The CUDA kernel selects the relevant adjacent pair from the block peak, reuses the DAS score and encodes once. It checks both pairs for exceptional FP32 rounding at the predecessor of 0.25. The PyTorch FP32 reference evaluates both scores together.

Use `quant.ops.mxfp4_das.quantize_mxfp4_python` or `quantize_mxfp4_cuda` to compare `floor`, `das`, `das-opt` and `naive` on the same backend. Both accept `axis` and `return_scale=True`, pad partial blocks, and preserve the input dtype (FP32, BF16 or FP16). The Python path can fuse the DAS score and reduction with `compile_score=True` on PyTorch 2+. QAT dispatches both DAS policies and direct MSE to PyTorch on CPU and to the lazy-built kernel on CUDA, which requires a local CUDA toolkit.

`rounding="ef"` is the generic WGRAD-only error-feedback option. It is independent of scale selection: `floor` uses the OCP floor scale, `uos` uses the UOS scale, and `das` evaluates two complete feedback trajectories at the floor scale and twice that scale, choosing the smaller actual block SSE and keeping the floor scale on ties. `rounding="ef_uos"` remains a compatibility alias for `scale_rule="uos", rounding="ef"`; existing configurations keep their numerical meaning. Feedback uses the gradient operand, while the activation operand estimates one global through-origin coefficient from within-B32 adjacent products. The coefficient is a least-squares ratio, not an unconditional Pearson correlation. Carry starts at zero for each B32 block and is clipped to `[-1, 1]`.

EF-DAS has a block-local guarantee only: for the same beta and feedback recurrence, its selected reconstruction SSE is no larger than either candidate trajectory. It does not imply a complete WGRAD, optimizer, or training-quality guarantee. The current feedback implementation is a Triton GPU path; ordinary nearest DAS continues to use the existing native CUDA QDQ path.

```python
quant = {
    "format": "mxfp4",
    "block_size": 32,
    "fwd": {"scale_rule": "das", "rounding": "nearest"},
    "dgrad": {"scale_rule": "das", "rounding": "nearest"},
    "wgrad": {"scale_rule": "das", "rounding": "nearest"},
}
```

For the separate EF-UOS experiment, set only `wgrad` to `{"scale_rule": "uos", "rounding": "ef_uos"}` and leave the other GEMM roles on their desired ordinary-rounding policies.

## 📋 目录

- [功能特性](#功能特性)
- [支持的量化格式](#支持的量化格式)
- [安装](#安装)
- [快速开始](#快速开始)
- [使用示例](#使用示例)
- [项目结构](#项目结构)
- [API文档](#api文档)
- [性能基准](#性能基准)
- [贡献指南](#贡献指南)
- [许可证](#许可证)

## ✨ 功能特性

- **多种量化格式支持**：MXFP (E4M3/E5M2)、HiFP、FP8、FP4等
- **多平台支持**：CPU、GPU (CUDA)、NPU (Ascend 910B)
- **高效实现**：优化的量化算法，支持块级共享指数
- **PyTorch集成**：无缝集成PyTorch，支持自动求导
- **灵活配置**：可自定义量化参数（指数位、尾数位、块大小等）

## 🎯 支持的量化格式

### MXFP (Mixed-Precision Floating Point)
- **MXFP8 E4M3**: 8位，4位指数，3位尾数
- **MXFP8 E5M2**: 8位，5位指数，2位尾数
- **MXFP6 E3M2**: 6位，3位指数，2位尾数
- **MXFP4 E2M1**: 4位，2位指数，1位尾数

### HiFP (Hierarchical Floating Point)
- **HiF8**: 8位混合精度浮点量化
- **HiF4**: 4位混合精度浮点量化 (hifx4_v12)
- **HiF2/3/5**: 支持2-5位变体

### 其他格式
- **FP16/BF16**: 标准半精度浮点
- **NVF4**: 4位NV浮点量化
- **NF4**: 4位NormalFloat量化

## 🚀 安装

### 环境要求

- Python 3.7+
- PyTorch 1.8+
- NumPy

### 基础安装

```bash
# 克隆仓库
git clone https://github.com/Charles2530/fake_quant_ops.git
cd fake_quant_ops

# 安装依赖
pip install torch numpy
```

### NPU支持（可选）

如果需要NPU加速支持（Ascend 910B），需要额外安装：

```bash
# 安装torch_npu
pip install torch_npu

# 编译NPU算子
cd utils/quant_cy_npu
./build.sh
```

## 📖 快速开始

### 基本量化示例

```python
import torch
from quant.ops.mxfp import _quantize_mx, mxfp_matmul
from quant.ops.hifp import quant_hif8, hifp_matmul
from quant.ops.qtype import QType

# 创建测试张量
x = torch.randn(1024, 1024).cuda()

# MXFP8量化
x_mxfp8 = _quantize_mx(
    x, 
    scale_bits=8, 
    elem_format='fp8_e4m3',
    shared_exp_method="max",
    axes=-1,
    block_size=16
)

# HiF8量化
x_hif8 = quant_hif8(x)

print(f"Original shape: {x.shape}")
print(f"MXFP8 shape: {x_mxfp8.shape}")
print(f"HiF8 shape: {x_hif8.shape}")
```

### 矩阵乘法量化

```python
import torch
from quant.ops.mxfp import mxfp_matmul
from quant.ops.hifp import hifp_matmul

# 创建输入矩阵
A = torch.randn(1024, 1024).cuda()
B = torch.randn(1024, 1024).cuda()

# MXFP8矩阵乘法
C_mxfp8 = mxfp_matmul(A, B, elem_format='fp8_e4m3', block_size=32)

# HiF8矩阵乘法
C_hif8 = hifp_matmul(A, B)

# 对比精度
C_fp32 = torch.matmul(A, B)
print(f"FP32 vs MXFP8 MSE: {torch.mean((C_fp32 - C_mxfp8) ** 2).item():.6f}")
print(f"FP32 vs HiF8 MSE: {torch.mean((C_fp32 - C_hif8) ** 2).item():.6f}")
```

## 💡 使用示例

### 1. 使用QType定义量化类型

```python
from quant.ops.qtype import QType

# 定义MXFP4量化类型
qtype_mxfp4 = QType('mxfp4')  # 等价于 e2m1k8b32c

# 定义MXFP8 E4M3量化类型
qtype_mxfp8_e4m3 = QType('mxfp8e4m3')  # 等价于 e4m3k8b32c

# 定义HiF8量化类型
qtype_hif8 = QType('hif8')

# 定义自定义量化类型
qtype_custom = QType('e3m2k8b16c')  # 3位指数，2位尾数，8位共享指数，块大小16

# 指定量化维度
qtype_with_dim = QType('hif8').dim(-1)  # 在最后一个维度量化
```

### 2. QKV量化（用于Transformer）

```python
from quant.operators import quant_dequant_qkv

# 假设q, k, v是Transformer的query, key, value张量
q = torch.randn(32, 128, 1024).cuda()
k = torch.randn(32, 128, 1024).cuda()
v = torch.randn(32, 128, 1024).cuda()

# 量化QKV（保持梯度）
q_q, k_q, v_q = quant_dequant_qkv(q, k, v, forward_format='mxfp8_e4m3')
```

### 3. 通用张量量化

```python
from quant.operators import quant_dequant_tensor_with_backward

x = torch.randn(1024, 1024).cuda()
x_quantized = quant_dequant_tensor_with_backward(x, forward_format='mxfp8_e5m2')
```

### 4. 批量矩阵乘法（BAddBmm）

```python
from quant.operators import quant_baddbmm
from quant.ops.hifp import hifp_baddbmm

# 批量矩阵乘法
batch1 = torch.randn(10, 1024, 512).cuda()
batch2 = torch.randn(10, 512, 1024).cuda()
input_tensor = torch.randn(10, 1024, 1024).cuda()

# MXFP8批量矩阵乘法
output_mxfp = quant_baddbmm(input_tensor, batch1, batch2, forward_format='mxfp8_e4m3')

# HiF8批量矩阵乘法
output_hif = hifp_baddbmm(input_tensor, batch1, batch2, beta=1.0, alpha=1.0)
```

### 5. 量化误差分析

```python
import torch
from quant.ops.mxfp import _quantize_mx
from quant.ops.hifp import quant_hif8

x = torch.randn(1024, 1024).cuda()

# MXFP8量化
x_mxfp8 = _quantize_mx(
    x, scale_bits=8, elem_format='fp8_e4m3',
    shared_exp_method="max", axes=-1, block_size=16
)

# HiF8量化
x_hif8 = quant_hif8(x)

# 计算误差
mse_mxfp8 = torch.mean((x - x_mxfp8) ** 2)
mse_hif8 = torch.mean((x - x_hif8) ** 2)
max_err_mxfp8 = torch.max(torch.abs(x - x_mxfp8))
max_err_hif8 = torch.max(torch.abs(x - x_hif8))

print(f"MXFP8 - MSE: {mse_mxfp8.item():.6f}, Max Error: {max_err_mxfp8.item():.6f}")
print(f"HiF8  - MSE: {mse_hif8.item():.6f}, Max Error: {max_err_hif8.item():.6f}")
```

## 📁 项目结构

```
fake_quant_ops/
├── quant/                    # 基础量化实现
│   ├── __init__.py
│   ├── qat.py               # QAT 策略、激活和 Linear
│   ├── operators.py         # 兼容旧版张量和 QKV 接口
│   └── ops/                 # MXFP、HiFP、NVFP 和原生内核
│
├── quant_npu/               # NPU相关量化实现
│   ├── __init__.py
│   ├── qtype.py             # NPU量化类型
│   ├── mxfp_npu.py          # NPU MXFP实现
│   └── hifp_npu.py          # NPU HiFP实现
│
├── utils/                   # 工具和测试代码
│   ├── test_dtype.py        # 量化误差测试
│   ├── mxfp_scaling_test.py # MXFP缩放测试
│   ├── plot_loss_curve.py   # 损失曲线绘制
│   ├── saver/               # 量化保存器
│   │   ├── mxfp_saver.py
│   │   ├── hifp_saver.py
│   │   └── bf16_saver.py
│   └── quant_cy_npu/        # NPU C++扩展
│       ├── setup.py
│       ├── build.sh
│       ├── README.md
│       └── quant_cy_npu/
│           └── base/
│               ├── QType.py
│               ├── QTensor.py
│               └── QFunc/
│
└── README.md                # 项目说明文档
```

## 📚 API文档

### MXFP量化

#### `_quantize_mx(A, scale_bits, elem_format, shared_exp_method, axes, block_size, round, flush_fp32_subnorms, minus_exp)`

MXFP量化核心函数。

**参数：**
- `A`: 输入张量
- `scale_bits`: 共享指数位数（通常为8）
- `elem_format`: 元素格式（'fp8_e4m3', 'fp8_e5m2', 'fp6_e3m2', 'fp4_e2m1'等）
- `shared_exp_method`: 共享指数选择方法（'max'或'none'）
- `axes`: 共享指数的轴
- `block_size`: 块大小（0表示不使用块）
- `round`: 舍入方法（'nearest', 'floor', 'even', 'dither'）
- `flush_fp32_subnorms`: 是否将FP32次正规数刷新为0
- `minus_exp`: 指数偏移量

**返回：** 量化后的张量

#### `mxfp_matmul(A, B, elem_format='fp8_e5m2', block_size=32)`

MXFP矩阵乘法，支持自动求导。

#### `quant_baddbmm(input, batch1, batch2, beta=1.0, alpha=1.0, forward_format='mxfp8_e4m3')`

MXFP批量矩阵乘法。

### HiFP量化

#### `quant_hif8(x, Q=None, qdim=-1)`

HiF8量化函数。

**参数：**
- `x`: 输入张量
- `Q`: QType对象（可选）
- `qdim`: 量化维度

**返回：** 量化后的张量

#### `hifp_matmul(A, B)`

HiF8矩阵乘法。

#### `hifp_baddbmm(input, batch1, batch2, beta=1.0, alpha=1.0)`

HiF8批量矩阵乘法。

### QType类

#### `QType(desc)`

量化类型定义类。

**支持的格式：**
- `'mxfp4'`, `'mxfp6e3m2'`, `'mxfp8e4m3'`, `'mxfp8e5m2'`
- `'hif8'`, `'hifx2_v12'`, `'hifx3_v12'`, `'hifx4_v12'`, `'hifx5_v12'`
- `'fp16'`, `'fp32'`, `'bf16'`
- `'nvf4'`
- 自定义格式：`'e<exp_bits>m<man_bits>k<k_bits>b<block_size>[c]'`

**方法：**
- `dim(dim)`: 设置量化维度（返回新对象）
- `dim_(dim)`: 设置量化维度（原地修改）
- `copy()`: 复制QType对象

## ⚡ 性能基准

在NVIDIA A100 GPU上的典型性能表现：

| 量化格式 | 输入大小 | 量化延迟 | 内存节省 | 精度损失 (MSE) |
|---------|---------|---------|---------|---------------|
| MXFP8 E4M3 | 1024×1024 | ~0.15ms | 75% | ~1e-4 |
| MXFP8 E5M2 | 1024×1024 | ~0.15ms | 75% | ~1e-3 |
| MXFP4 | 1024×1024 | ~0.12ms | 87.5% | ~1e-2 |
| HiF8 | 1024×1024 | ~0.18ms | 75% | ~5e-4 |
| HiF4 | 1024×1024 | ~0.14ms | 87.5% | ~1e-2 |

*注：实际性能可能因硬件配置和软件版本而异*

## 🔧 开发与测试

### 运行测试

```bash
# 测试量化误差
python utils/test_dtype.py <tensor_file> --format hifp8

# 测试MXFP缩放
python utils/mxfp_scaling_test.py

# 快速测试NPU算子（如果已安装）
cd utils/quant_cy_npu
python quick_test.py
```

### 构建NPU扩展

```bash
cd utils/quant_cy_npu
./build.sh
```

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 Apache License 2.0 许可证。详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- 感谢所有为量化技术做出贡献的研究者和开发者
- 特别感谢PyTorch团队提供的优秀框架

## 📮 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 Issue: [GitHub Issues](https://github.com/Charles2530/fake_quant_ops/issues)

---

**注意**: 本项目仍在积极开发中，API可能会有变化。建议在生产环境使用前进行充分测试。



