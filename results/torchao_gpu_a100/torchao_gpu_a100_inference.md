# DeepSpeed × TorchAO A100 推理实验：INT8 dynamic Linear

日期：2026-12-04
分支：`npu-moe-torchao-grouped-mm`
HEAD：`b0bd82eb Generalize TorchAO training quantization formats`

配套训练实验文档：`torchao_gpu_a100_training.md`

## 1. 结论

在 A100 上新增了 `int8_dynamic` 格式，通过 DeepSpeed 的 `quantization.torchao` 配置启用 TorchAO 的 `Int8DynamicActivationInt8WeightConfig`，对 dense Llama 模型的 56 个 Linear 做 INT8 前向：

- BF16：106.40 ms，76,990 tok/s；
- INT8 dynamic：76.97 ms，106,428 tok/s；
- **1.382× 前向加速**；
- 模型权重从 2.885 GiB 降到 1.566 GiB，**1.84× 下降**；
- 实际转换 56 个 Linear。

这是 **forward-only / inference** 实验，不是训练实验。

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

## 3. 分支原有 TorchAO 能力

当前分支用 `TorchAOFormat` registry 管理格式：

```text
deepspeed/runtime/quantization/torchao_formats.py
deepspeed/runtime/quantization/formats/hifloat8.py
deepspeed/runtime/quantization/formats/int8.py
deepspeed/runtime/quantization/torchao.py
deepspeed/runtime/quantization/quantizer.py
```

模块选择只选：

- 精确类型为 `torch.nn.Linear` 的模块；
- AutoEP 的 `GroupedExperts`。

### 3.1 HiFloat8 在 A100 上不可用

`hifloat8` 的 `build_recipe()` 向 accelerator 查询 backend；只有 NPU accelerator 注册了它。A100 上显式报错：

```text
RuntimeError: hifloat8 selected 1 Linear and 0 AutoEP modules, but its backend or
recipe failed before conversion: No hifloat8 training backend for cuda:0
```

### 3.2 原有 `int8` 是 QAT

`formats/int8.py` 使用：

```python
IntxFakeQuantizeConfig(...)
QATConfig(weight_config=weight, step="prepare")
```

这是 fake quantization：

- 权重仍是 BF16；
- GEMM 仍是 BF16；
- 主要用于量化感知训练，不是低精度 GEMM 吞吐。

因此新增了独立的 `int8_dynamic` 格式，避免和 QAT 混淆。

## 4. `int8_dynamic` 实现

文件：

```text
deepspeed/runtime/quantization/formats/int8_dynamic.py
```

核心：

```python
NAME = "int8_dynamic"

def build_recipe(policy, has_linear, has_experts, device):
    if has_experts:
        raise RuntimeError(f"{NAME} has no TorchAO handler for DeepSpeed GroupedExperts")
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig
    return Int8DynamicActivationInt8WeightConfig()
```

它和 HiFloat8 走同一条链路：

```text
deepspeed.initialize
  → TorchAOQuantizer.convert()
  → configure_torchao(model, "int8_dynamic", recipe, device)
  → _select_modules(): 选出 nn.Linear
  → build_recipe(): Int8DynamicActivationInt8WeightConfig()
  → quantize_(model, FqnToConfig({FQN: config}))
```

### 配置

```json
"quantization": {
  "torchao": {
    "format": "int8_dynamic",
    "config": {
      "enabled": true,
      "module_name_patterns": ["*"],
      "min_numel": 0
    }
  }
}
```

## 5. 模型结构

使用 `transformers.LlamaModel`，不是 `LlamaForCausalLM`，没有 `lm_head`，也没有 tokenizer/loss。随机初始化，BF16，约 1.55B 参数（2.885 GiB BF16）。

```python
cfg = LlamaConfig(
    vocab_size=32000,
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=8,
    num_attention_heads=32,
    num_key_value_heads=8,      # GQA, head_dim = 128
    max_position_embeddings=2048,
)
model = LlamaModel(cfg).to(dtype=torch.bfloat16)
```

| 组件 | 规格 | 是否走 INT8 |
|---|---|---:|
| token embedding | 32000 × 4096，`nn.Embedding` | 否，BF16 |
| decoder layer × 8 | Llama decoder block | — |
| `self_attn.q_proj` | 4096 → 4096 | ✅ |
| `self_attn.k_proj` | 4096 → 1024 | ✅ |
| `self_attn.v_proj` | 4096 → 1024 | ✅ |
| `self_attn.o_proj` | 4096 → 4096 | ✅ |
| `mlp.gate_proj` | 4096 → 11008 | ✅ |
| `mlp.up_proj` | 4096 → 11008 | ✅ |
| `mlp.down_proj` | 11008 → 4096 | ✅ |
| input/post-attention RMSNorm | 4096 | 否，BF16 |
| final RMSNorm | 4096 | 否，BF16 |
| `lm_head` | 无 | — |

每层 7 个 Linear：

```text
8 layers × (q, k, v, o, gate, up, down) = 56 Linear
```

这与 `converted: 56` 一致。

输入直接给 `inputs_embeds`：

```python
x = torch.randn(4, 2048, 4096, device="cuda", dtype=torch.bfloat16)
model(inputs_embeds=x)
```

所以这是纯 Transformer block 的 forward，不包含 embedding lookup、LM head、loss 和 backward。

## 6. INT8 dynamic activation/weight 技术说明

对一层 Linear：

- 输入 \(X \in \mathbb{R}^{M \times K}\)
- 权重 \(W \in \mathbb{R}^{N \times K}\)

### 6.1 激活：per-token 动态量化

\[
s_x[i] = \frac{\max_j |X[i,j]|}{127}
\]

\[
X_q[i,j] = \mathrm{round}(X[i,j] / s_x[i]) \in [-127, 127]
\]

`s_x` 在每次 forward 时根据当前 batch 现算，不需要校准数据。

### 6.2 权重：per-output-channel 静态量化

\[
s_w[n] = \frac{\max_k |W[n,k]|}{127}
\]

\[
W_q[n,k] = \mathrm{round}(W[n,k] / s_w[n])
\]

权重在 `quantize_()` 时量化一次，以 INT8 存储。

### 6.3 前向

```text
X_bf16 [M, K]
  → 每行 amax，算 s_x
  → X_q int8 [M, K]
  → INT8 GEMM: Y_int32 = X_q @ W_q.T
  → Y_bf16 = Y_int32 * s_x[:, None] * s_w[None, :]
  → + bias
```

INT8 GEMM 使用 INT8 Tensor Core，INT32 累加；scale 在 GEMM 后乘回。

### 6.4 `torch.compile` 是必需的

动态量化包含求 amax、算 scale、round/cast、GEMM、输出 scale。Eager 模式下这些 kernel 很碎，可能吃掉 GEMM 收益；`torch.compile` 融合/代码生成后才稳定得到 1.38×。

### 6.5 哪些东西没有量化

- embedding；
- RMSNorm；
- RoPE / attention score / softmax；
- residual add；
- 不存在 lm_head。

收益严格来自 56 个 Linear 的 INT8 GEMM 和 INT8 权重带宽。

## 7. DeepSpeed config 结果

模型：8 层 Llama，hidden 4096，intermediate 11008，batch 4×2048 = 8192 tokens；两个 arm 都经过 DeepSpeed 初始化并 `torch.compile`；3 轮，每轮 10 次 forward。

| DeepSpeed arm | Forward (ms) | Tokens/s | 模型权重 |
|---|---:|---:|---:|
| BF16 + compile | 106.40 | 76,990 | 2.885 GiB |
| `int8_dynamic` + compile | 76.97 | 106,428 | 1.566 GiB |

- **1.382×**
- 权重 **1.84×** 下降（含未量化的 BF16 embedding）
- 转换 56 个 Linear
- `engine.torchao_quantization_format()` = `"int8_dynamic"`

原始三轮：

| Arm | Round 1 | Round 2 | Round 3 | Mean |
|---|---:|---:|---:|---:|
| BF16 | 106.109 | 106.547 | 106.554 | 106.403 |
| int8_dynamic | 77.023 | 76.881 | 77.012 | 76.972 |

结果文件：

```text
results/torchao_gpu_a100/ds_bf16.json
results/torchao_gpu_a100/ds_int8_dynamic.json
```

## 8. 直接 TorchAO API 对照

排除 DeepSpeed engine/config 的影响，直接使用 TorchAO API：

```python
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

model = LlamaModel(cfg).to("cuda", torch.bfloat16).eval()
quantize_(model, Int8DynamicActivationInt8WeightConfig())
model = torch.compile(model)
```

| Arm | Forward (ms) | Tokens/s | 模型权重 |
|---|---:|---:|---:|
| BF16 + compile | 106.49 | 76,926 | 2.885 GiB |
| INT8 dynamic + compile | 76.82 | 106,633 | 1.566 GiB |

**1.386×**，与 DeepSpeed config 的 1.382× 一致，说明收益来自 TorchAO，不是配置路径差异。

原始三轮：

| Arm | Round 1 | Round 2 | Round 3 | Mean |
|---|---:|---:|---:|---:|
| BF16 | 106.03 | 106.80 | 106.65 | 106.49 |
| INT8 dynamic | 76.83 | 76.74 | 76.90 | 76.82 |

结果文件：

```text
results/torchao_gpu_a100/dense_forward_8l.json
```

## 9. 限制

- `Int8DynamicActivationInt8WeightConfig` 是 **inference-only**，没有 `dx/dw` backward；
- 只有 `nn.Linear` 走 INT8，LayerNorm、softmax、激活等仍是 BF16；
- 小 batch、窄层或 shape 频繁变化时，量化开销可能超过收益；
- 需要 `torch.compile`；
- 不是 QAT，也不是 INT8 mixed-precision training；
- 训练/LoRA 实验见 `torchao_gpu_a100_training.md`。

## 10. 脚本使用说明

所有命令都从 DeepSpeed 仓库根目录执行。示例使用 `CUDA_VISIBLE_DEVICES=0`；换卡时改这个环境变量和 `MASTER_PORT`。

### 10.1 DeepSpeed config benchmark

脚本：

```text
results/torchao_gpu_a100/bench_dense_deepspeed.py
```

两个 arm 分开进程跑：

```bash
# BF16
CUDA_VISIBLE_DEVICES=0 DS_ACCELERATOR=cuda \
RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29576 \
python results/torchao_gpu_a100/bench_dense_deepspeed.py \
  --layers 8 --rounds 3 --out results/torchao_gpu_a100/ds_bf16.json

# int8_dynamic
CUDA_VISIBLE_DEVICES=0 DS_ACCELERATOR=cuda \
RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29577 \
python results/torchao_gpu_a100/bench_dense_deepspeed.py \
  --layers 8 --rounds 3 --quantize \
  --out results/torchao_gpu_a100/ds_int8_dynamic.json
```

参数：

| 参数 | 作用 |
|---|---|
| `--layers` | Llama 层数，默认 8 |
| `--batch` / `--seq` | 每步 tokens = batch × seq，默认 4×2048 |
| `--rounds` / `--iters` / `--warmup` | 轮数、每轮计时次数、warmup 次数 |
| `--quantize` | 启用 `quantization.torchao.format="int8_dynamic"` |
| `--out` | 结果 JSON 路径 |

输出字段：`arm`、`format`、`converted`、`rounds_ms`、`mean_ms`、`tokens_per_s`、`weight_gib`。

### 10.2 直接 TorchAO API benchmark

脚本：

```text
results/torchao_gpu_a100/bench_dense_forward.py
```

```bash
CUDA_VISIBLE_DEVICES=0 python results/torchao_gpu_a100/bench_dense_forward.py \
  --layers 8 --rounds 3 --out results/torchao_gpu_a100/dense_forward_8l.json
```

这个脚本不经过 DeepSpeed engine；它用 `quantize_(model, Int8DynamicActivationInt8WeightConfig())` 直接验证 TorchAO 本身的前向收益。

### 10.3 相关文件

```text
deepspeed/runtime/quantization/formats/int8_dynamic.py
results/torchao_gpu_a100/bench_dense_deepspeed.py
results/torchao_gpu_a100/bench_dense_forward.py
results/torchao_gpu_a100/ds_bf16.json
results/torchao_gpu_a100/ds_int8_dynamic.json
results/torchao_gpu_a100/dense_forward_8l.json
```
