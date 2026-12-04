"""Dense-model TorchAO INT8 linear quantization microbenchmark (A100).

Compares a BF16 Llama-architecture stack against the same model after TorchAO's
Int8DynamicActivationInt8WeightConfig, with both arms compiled by torch.compile.
This is a forward/inference benchmark; see summary.md for the training status.
"""

import argparse
import json
import statistics

import torch
from transformers import LlamaConfig, LlamaModel

from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_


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
    x = torch.randn(args.batch, args.seq, args.hidden, device="cuda", dtype=torch.bfloat16)
    tokens = args.batch * args.seq

    base = LlamaModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    bf16_bytes = weight_bytes(base)
    base = torch.compile(base)
    bf16_rounds = [timing_forward(base, x, args.iters, args.warmup) for _ in range(args.rounds)]
    print(f"bf16 compiled rounds ms: {[round(v, 2) for v in bf16_rounds]}, mean {statistics.mean(bf16_rounds):.2f}",
          flush=True)
    print(f"bf16 weights: {bf16_bytes / 2**30:.3f} GiB", flush=True)
    del base
    torch.cuda.empty_cache()

    quant = LlamaModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    quantize_(quant, Int8DynamicActivationInt8WeightConfig())
    int8_bytes = weight_bytes(quant)
    quant = torch.compile(quant)
    int8_rounds = [timing_forward(quant, x, args.iters, args.warmup) for _ in range(args.rounds)]
    print(f"int8 compiled rounds ms: {[round(v, 2) for v in int8_rounds]}, mean {statistics.mean(int8_rounds):.2f}",
          flush=True)
    print(f"int8 weights: {int8_bytes / 2**30:.3f} GiB", flush=True)

    bf16_mean = statistics.mean(bf16_rounds)
    int8_mean = statistics.mean(int8_rounds)
    result = {
        "model": {
            "layers": args.layers,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "batch": args.batch,
            "seq": args.seq,
            "tokens": tokens,
        },
        "bf16_ms": bf16_rounds,
        "int8_dynamic_ms": int8_rounds,
        "bf16_weight_gib": bf16_bytes / 2**30,
        "int8_weight_gib": int8_bytes / 2**30,
        "bf16_tokens_per_s": tokens / (bf16_mean / 1000),
        "int8_tokens_per_s": tokens / (int8_mean / 1000),
        "speedup": bf16_mean / int8_mean,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
