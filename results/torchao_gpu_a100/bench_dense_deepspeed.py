"""Dense-model benchmark driven by DeepSpeed's quantization.torchao config.

The int8_dynamic format is the GPU counterpart of the HiFloat8 format: same TorchAO
registry and ``quantization.torchao`` entry point, backed by TorchAO's dynamic INT8
activation/weight inference path. Run one arm per process.
"""

import argparse
import json
import statistics

import deepspeed
import torch
from transformers import LlamaConfig, LlamaModel


def weight_bytes(model):
    total = 0
    for param in model.parameters():
        qdata = getattr(param, "qdata", None)
        if qdata is not None:
            total += qdata.numel() * qdata.element_size()
            for name in ("scale", "zero_point"):
                extra = getattr(param, name, None)
                if extra is not None:
                    total += extra.numel() * extra.element_size()
        else:
            total += param.numel() * param.element_size()
    return total


def timing_forward(model, x, iters, warmup):
    with torch.no_grad():
        for _ in range(warmup):
            model(inputs_embeds=x)
        torch.cuda.synchronize()
        values = []
        for _ in range(iters):
            start = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            start.record()
            model(inputs_embeds=x)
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
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--quantize", action="store_true")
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
    }
    if args.quantize:
        ds_config["quantization"] = {
            "torchao": {
                "format": "int8_dynamic",
                "config": {
                    "enabled": True,
                    "module_name_patterns": ["*"],
                    "min_numel": 0,
                },
            }
        }

    engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config)
    converted = tuple(getattr(engine, "trainable_quantized_module_names", ()))
    fmt = engine.torchao_quantization_format()
    model = torch.compile(engine.module)
    rounds = [timing_forward(model, x, args.iters, args.warmup) for _ in range(args.rounds)]
    mean = statistics.mean(rounds)
    result = {
        "arm": "int8_dynamic" if args.quantize else "bf16",
        "format": fmt,
        "converted": len(converted),
        "model": {
            "layers": args.layers,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "batch": args.batch,
            "seq": args.seq,
            "tokens": args.batch * args.seq,
        },
        "rounds_ms": rounds,
        "mean_ms": mean,
        "tokens_per_s": (args.batch * args.seq) / (mean / 1000),
        "weight_gib": weight_bytes(engine.module) / 2**30,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
