# DeepSpeed × TorchAO A100 训练实验：INT8 base + BF16 LoRA

日期：2026-12-04
分支：`npu-moe-torchao-grouped-mm`
HEAD：`b0bd82eb Generalize TorchAO training quantization formats`

配套推理实验文档：`torchao_gpu_a100_inference.md`

## 1. 结论

实现了 `int8_train` 训练格式，并在 A100 上跑通冻结 base + rank-8 LoRA：

- 8 层 Llama，56 个 base Linear 全部冻结；
- base 的 forward 和 dx 走 TorchAO INT8 GEMM；
- LoRA A/B 保持 BF16，只更新 LoRA 参数；
- BF16 LoRA：284.63 ms/step，28,782 tok/s；
- INT8 base LoRA：233.52 ms/step，35,081 tok/s；
- **1.219× 训练步加速**；
- 56 个 base Linear 全部转换，LoRA adapter 未转换。

全参数训练（dx+dw）也已实现并跑通，但当前 A100 上比 BF16 慢，不作为加速结论。

## 2. 环境

| 项 | 值 |
|---|---|
| GPU | 1×NVIDIA A100-SXM4-80GB |
| Compute capability | (8, 0) |
| torch | 2.14.1+cu126 |
| torchao | 0.18.0 |
| transformers | 5.20.2 |
| Triton | 可用 |
| DeepSpeed | 当前分支 `npu-moe-torchao-grouped-mm` |

## 3. 为什么不用原生 `Int8MixedPrecisionTrainingConfig`

先放大了单层 shape 复测 TorchAO 原生 `Int8MixedPrecisionTrainingConfig`（module-swap + `torch.compile`）：

| Shape (M×K→N) | BF16 | INT8 mixed | speedup |
|---|---:|---:|---:|
| 32768×8192→8192 | 35.3 ms | 51.0 ms | 0.69× |
| 65536×8192→8192 | 69.5 ms | 100.2 ms | 0.69× |
| 32768×16384→16384 | 136.3 ms | 186.5 ms | 0.73× |
| 65536×16384→16384 | 277.4 ms | 362.9 ms | 0.76× |
| 32768×4096→28672 | 65.0 ms | 105.2 ms | 0.62× |

放大 shape 后仍然更慢。原生的实现每层每个 GEMM 都重新量化 weight/activation，且 dw 还要额外量化转置后的 input 和 output gradient；A100 上 BF16 cuBLAS 很强，这些开销吃掉了 INT8 tensor-core 收益。

因此改为自定义训练格式：**权重 frozen 时预量化并缓存，只对激活/梯度做动态量化**。

## 4. `int8_train` 实现

新增文件：

```text
deepspeed/runtime/quantization/formats/int8_train.py
deepspeed/runtime/quantization/int8_training.py
```

`int8_train` 走与 HiFloat8 相同的 `TorchAOFormat` registry、`TorchAOQuantizer` 和 `configure_torchao`。`build_recipe()` 返回自定义 TorchAO config，`register_quantize_module_handler` 把选中的 `nn.Linear` 替换为 `Int8TrainingLinear`。

### 三个 GEMM

| 路径 | 实现 |
|---|---|
| forward | INT8 activation × INT8 weight |
| dx | INT8 output gradient × INT8 weight-transpose |
| dw | INT8 transposed input × INT8 transposed output gradient |

底层使用 TorchAO：

```python
from torchao.kernel import int_scaled_matmul
from torchao.prototype.quantized_training.int8 import quantize_int8_rowwise
```

### 两种权重模式

**frozen weight（LoRA base）**

- 首次 forward 预量化并缓存两套 weight layout：
  - forward 用的 `[N, K]` 行量化；
  - dx 用的 `weight.T` 行量化；
- 之后每个训练步只量化 activation / gradient；
- 不计算 dw（base 冻结）。

**trainable weight（全参数训练）**

- 每步重新量化 weight 的 forward/dx 两套 layout；
- 计算 dw：额外量化转置后的 input 和 output gradient；
- 功能可用，但当前 A100 上比 BF16 慢。

配置：

```json
"quantization": {
  "torchao": {
    "format": "int8_train",
    "config": {
      "enabled": true,
      "module_name_patterns": ["*.base"],
      "min_numel": 0
    }
  }
}
```

## 5. 模型结构

实验模型：`transformers.LlamaModel`

- 8 层；
- hidden 4096；
- intermediate 11008；
- 32 attention heads / 8 KV heads；
- GQA，head_dim = 128；
- 没有 `lm_head`；
- 输入直接给 `inputs_embeds`；
- base 约 1.55B 参数。

每个 Linear 被包成 `LoRALinear`：

```text
base:   原始 nn.Linear，权重冻结
lora_a: in_features → 8
lora_b: 8 → out_features
scale:  alpha / rank = 16 / 8 = 2
```

每层 7 个 Linear：

| Linear | base shape | LoRA A | LoRA B |
|---|---:|---:|---:|
| `q_proj` | 4096→4096 | 4096→8 | 8→4096 |
| `k_proj` | 4096→1024 | 4096→8 | 8→1024 |
| `v_proj` | 4096→1024 | 4096→8 | 8→1024 |
| `o_proj` | 4096→4096 | 4096→8 | 8→4096 |
| `gate_proj` | 4096→11008 | 4096→8 | 8→11008 |
| `up_proj` | 4096→11008 | 4096→8 | 8→11008 |
| `down_proj` | 11008→4096 | 11008→8 | 8→4096 |

合计：

```text
8 layers × 7 Linear = 56 base Linear
```

- 56 个 base weight 全部冻结；
- 56 个 LoRA A/B 全部 BF16 可训练；
- `int8_train` 的 `module_name_patterns=["*.base"]` 只转换 base Linear；
- LoRA A/B 不转换，保持 BF16。

## 6. 训练设置

| 项 | 值 |
|---|---|
| 模型 | LlamaModel 8 层，hidden 4096，intermediate 11008 |
| LoRA | rank 8，alpha 16，所有 56 个 Linear |
| Base | 全部冻结 |
| LoRA A/B | BF16，可训练 |
| batch | 4 |
| sequence | 2048 |
| tokens/step | 8192 |
| DeepSpeed | ZeRO-0，BF16 |
| Optimizer | AdamW，lr 1e-5 |
| 测量 | 3 轮，每轮 3 个 measured step |
| 编译 | 两个 arm 都 `torch.compile(engine.module)` |
| warmup | 3 步（避开首次 compile） |

## 7. LoRA 训练结果

| Arm | Step (ms) | Tokens/s | 转换的 base Linear |
|---|---:|---:|---:|
| BF16 base + LoRA | 284.63 | 28,782 | — |
| INT8 base + LoRA | 233.52 | 35,081 | 56 |

**1.219× step 加速。**

原始三轮：

| Arm | Round 1 | Round 2 | Round 3 | Mean |
|---|---:|---:|---:|---:|
| BF16 | 284.856 | 284.338 | 284.685 | 284.626 |
| int8_train | 233.076 | 233.371 | 234.106 | 233.518 |

结果文件：

```text
results/torchao_gpu_a100/lora_bf16.json
results/torchao_gpu_a100/lora_int8_train.json
```

### 这个结果符合什么形态

- 冻结 base 的 forward 和 dx 走 INT8 GEMM；
- LoRA A/B 仍走 BF16；
- 只更新 LoRA 参数；
- 56 个 base Linear 全部转换；
- LoRA adapter 未被转换。

### 注意事项

- `int8_train` 保留 BF16 weight，并额外缓存 INT8 forward/dx layout；
- 因此 **没有内存收益**，反而增加缓存内存；
- 测得的 `weight_gib` 只统计参数，不包含缓存；
- 目前 LoRA wrapper 是 benchmark 脚本里的最小实现，不是 DeepSpeed 正式 LoRA API。

## 8. 全参数 dx/dw 路径

`int8_train` 也支持 `weight.requires_grad=True` 的全参数训练，forward/dx/dw 都走 INT8。

单层 32768×8192→8192，`torch.compile`：

| 方案 | 训练步 |
|---|---:|
| BF16 | 51.0 ms |
| int8_train（dx+dw） | 131.8 ms |

**全参数训练当前更慢（0.39×）。** 原因：

- dw 需要额外量化转置后的 input 和 output gradient；
- weight 每步重新量化 forward/dx 两套 layout；
- A100 上 BF16 cuBLAS 很强，INT8 的量化/布局开销超过 tensor-core 收益。

同一脚本的 frozen base（forward+dx）单层结果：

| 方案 | 训练步 |
|---|---:|
| BF16 | 36.4 ms |
| int8_train frozen | 24.2 ms |

frozen 单层约 **1.51×**，但全参数 dx/dw **0.39×**。所以正收益结论只适用于 **frozen base + LoRA**。

## 9. 数值与限制

小 shape（M=8, K=16, N=32）对比 BF16：

| 路径 | 输出相对误差 | dx 相对误差 | dw 相对误差 |
|---|---:|---:|---:|
| frozen base | 0.79% | 0.77% | — |
| trainable | 0.79% | 0.77% | 0.66% |

这是**近似 INT8 训练**，不是精确 BF16 反传。当前只做了短 benchmark 和数值误差检查，没有做长跑收敛对比。

其他限制：

- 只支持 dense Linear，不支持 AutoEP GroupedExperts；
- 需要 `torch.compile`；
- 首轮编译很慢，必须给足 warmup；
- frozen 模式没有内存收益；
- 没有自动识别 PEFT/DeepSpeed LoRA；benchmark 的 `LoRALinear` 是脚本内实现；
- cold start compile 时间没有计入 step 时间；
- 全参数 dx/dw 路径功能可用，但目前不是加速路径。

## 10. 脚本使用说明

所有命令都从 DeepSpeed 仓库根目录执行。A100 单卡示例使用 `CUDA_VISIBLE_DEVICES=0`；换卡时改这个环境变量和 `MASTER_PORT`。

### 10.1 LoRA 训练 benchmark

脚本：

```text
results/torchao_gpu_a100/bench_dense_lora_deepspeed.py
```

两个 arm 分开进程跑：

```bash
# BF16 base + LoRA
CUDA_VISIBLE_DEVICES=0 DS_ACCELERATOR=cuda \
RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29590 \
python results/torchao_gpu_a100/bench_dense_lora_deepspeed.py \
  --layers 8 --batch 4 --seq 2048 --rank 8 --rounds 3 --iters 3 --warmup 3 \
  --out results/torchao_gpu_a100/lora_bf16.json

# int8_train base + LoRA
CUDA_VISIBLE_DEVICES=0 DS_ACCELERATOR=cuda \
RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29591 \
python results/torchao_gpu_a100/bench_dense_lora_deepspeed.py \
  --layers 8 --batch 4 --seq 2048 --rank 8 --rounds 3 --iters 3 --warmup 3 \
  --quantize --out results/torchao_gpu_a100/lora_int8_train.json
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--layers` | Llama 层数，默认 8 |
| `--batch` / `--seq` | 每步 tokens = batch × seq |
| `--rank` | LoRA rank，默认 8 |
| `--quantize` | 启用 `int8_train`，只转换 `*.base` |
| `--rounds` / `--iters` / `--warmup` | 轮数、每轮 measured steps、warmup steps |
| `--no-compile` | 关闭 `torch.compile`，用于排查/对照 |
| `--out` | 结果 JSON 路径 |

输出字段：`arm`、`format`、`converted`、`rounds_ms`、`mean_ms`、`tokens_per_s`、`weight_gib`、`lora_rank`。

注意：`--warmup` 太小会把首次 compile 时间算进结果；建议至少 3。表中数据就是 `--warmup 3`。

### 10.2 单层 frozen / trainable 训练 benchmark

脚本：

```text
results/torchao_gpu_a100/bench_int8_train_layer.py
```

frozen（forward+dx，LoRA base 场景）：

```bash
CUDA_VISIBLE_DEVICES=0 python results/torchao_gpu_a100/bench_int8_train_layer.py \
  --frozen --M 32768 --K 8192 --N 8192 \
  --out results/torchao_gpu_a100/layer_frozen.json
```

trainable（forward+dx+dw，全参数场景）：

```bash
CUDA_VISIBLE_DEVICES=0 python results/torchao_gpu_a100/bench_int8_train_layer.py \
  --trainable --M 32768 --K 8192 --N 8192 \
  --out results/torchao_gpu_a100/layer_trainable.json
```

输出 JSON 包含 `mode`、`shape`、`bf16_ms`、`int8_ms`、`speedup`。

### 10.3 数值检查

脚本：

```text
results/torchao_gpu_a100/probe_int8_train_numerics.py
```

```bash
CUDA_VISIBLE_DEVICES=0 python results/torchao_gpu_a100/probe_int8_train_numerics.py
```

输出 frozen 和 trainable 的 `output_rel`、`dx_rel`、`dw_rel`。当前结果约为 0.66%–0.79%。

### 10.4 相关文件

```text
deepspeed/runtime/quantization/formats/int8_train.py
deepspeed/runtime/quantization/int8_training.py
results/torchao_gpu_a100/bench_dense_lora_deepspeed.py
results/torchao_gpu_a100/bench_int8_train_layer.py
results/torchao_gpu_a100/probe_int8_train_numerics.py
results/torchao_gpu_a100/lora_bf16.json
results/torchao_gpu_a100/lora_int8_train.json
results/torchao_gpu_a100/layer_frozen.json
results/torchao_gpu_a100/layer_trainable.json
```

## 11. 与推理实验的关系

- 推理实验：`int8_dynamic`，forward-only，1.38×，权重内存 1.84× 下降；
- 训练实验：`int8_train`，frozen base + LoRA，1.22×，无内存收益；
- 两者共用同一套 `TorchAOFormat` registry 和 `quantization.torchao` 入口；
- 推理实验文档：`torchao_gpu_a100_inference.md`。
