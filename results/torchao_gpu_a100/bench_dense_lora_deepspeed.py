"""Dense-model LoRA training benchmark through DeepSpeed's TorchAO int8_train format.

Each Llama Linear is wrapped as a frozen base Linear plus BF16 LoRA A/B. The base Linear is
selected by the int8_train TorchAO format; LoRA adapters are left untouched. Run one arm per
process.
"""

import argparse
import json
import statistics

import deepspeed
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaModel


class LoRALinear(nn.Module):

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def wrap_lora(model, rank):
    for name, module in list(model.named_modules()):
        if type(module) is not nn.Linear:
            continue
        parent_name, _, child_name = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(module, rank=rank))


def weight_bytes(model):
    total = 0
    for param in model.parameters():
        qdata = getattr(param, "qdata", None)
        if qdata is not None:
            total += qdata.numel() * qdata.element_size()
            scale = getattr(param, "scale", None)
            if scale is not None:
                total += scale.numel() * scale.element_size()
        else:
            total += param.numel() * param.element_size()
    return total


def timeit_step(engine, x, iters, warmup):
    for _ in range(warmup):
        engine.zero_grad()
        loss = engine(inputs_embeds=x).last_hidden_state.float().square().mean()
        engine.backward(loss)
        engine.step()
    torch.cuda.synchronize()
    values = []
    for _ in range(iters):
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        engine.zero_grad()
        loss = engine(inputs_embeds=x).last_hidden_state.float().square().mean()
        engine.backward(loss)
        engine.step()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return statistics.mean(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=11008)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cfg = LlamaConfig(vocab_size=32000,
                      hidden_size=args.hidden,
                      intermediate_size=args.intermediate,
                      num_hidden_layers=args.layers,
                      num_attention_heads=32,
                      num_key_value_heads=8,
                      max_position_embeddings=args.seq)
    torch.manual_seed(0)
    model = LlamaModel(cfg).to(dtype=torch.bfloat16)
    wrap_lora(model, args.rank)
    x = torch.randn(args.batch, args.seq, args.hidden, device="cuda", dtype=torch.bfloat16)

    ds_config = {
        "train_batch_size": args.batch,
        "train_micro_batch_size_per_gpu": args.batch,
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 0
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": 1e-5
            }
        },
    }
    if args.quantize:
        ds_config["quantization"] = {
            "torchao": {
                "format": "int8_train",
                "config": {
                    "enabled": True,
                    "module_name_patterns": ["*.base"],
                    "min_numel": 0,
                },
            }
        }

    engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config)
    converted = tuple(getattr(engine, "trainable_quantized_module_names", ()))
    fmt = engine.torchao_quantization_format()
    if not args.no_compile:
        engine.module = torch.compile(engine.module)
    rounds = [timeit_step(engine, x, args.iters, args.warmup) for _ in range(args.rounds)]
    mean = statistics.mean(rounds)
    result = {
        "arm": "int8_train" if args.quantize else "bf16",
        "format": fmt,
        "converted": len(converted),
        "rounds_ms": rounds,
        "mean_ms": mean,
        "tokens_per_s": (args.batch * args.seq) / (mean / 1000),
        "weight_gib": weight_bytes(engine.module) / 2**30,
        "lora_rank": args.rank,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
