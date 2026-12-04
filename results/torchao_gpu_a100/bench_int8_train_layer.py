"""Single-Linear BF16 vs TorchAO INT8 training-step benchmark.

Modes:
  --frozen     frozen weight: forward + dx (LoRA/base-weight case)
  --trainable  trainable weight: forward + dx + dw

The INT8 path is the implementation in
deepspeed/runtime/quantization/int8_training.py. Run from the repository root.
"""

import argparse
import json
import statistics

import torch
import torch.nn as nn

from deepspeed.runtime.quantization.int8_training import (_Int8FrozenLinear, _Int8TrainableLinear,
                                                          _quantize_weight_for_dx, _quantize_weight_for_forward)


class Base(torch.nn.Module):

    def __init__(self, x, layer):
        super().__init__()
        self.x = x
        self.layer = layer

    def forward(self):
        return self.layer(self.x)


class Frozen(torch.nn.Module):

    def __init__(self, x, wq_f, ws_f, wq_dx, ws_dx):
        super().__init__()
        self.x = x
        self.wq_f = wq_f
        self.ws_f = ws_f
        self.wq_dx = wq_dx
        self.ws_dx = ws_dx

    def forward(self):
        return _Int8FrozenLinear.apply(self.x, self.wq_f, self.ws_f, self.wq_dx, self.ws_dx, None)


class Trainable(torch.nn.Module):

    def __init__(self, x, weight):
        super().__init__()
        self.x = x
        self.weight = weight

    def forward(self):
        return _Int8TrainableLinear.apply(self.x, self.weight, None)


def timeit(step, iters, warmup):
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    values = []
    for _ in range(iters):
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        step()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return statistics.mean(values)


def make_step(module, parameters):
    def step():
        for parameter in parameters:
            parameter.grad = None
        y = module()
        y.float().square().mean().backward()
    return torch.compile(step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--trainable", action="store_true")
    parser.add_argument("--M", type=int, default=32768)
    parser.add_argument("--K", type=int, default=8192)
    parser.add_argument("--N", type=int, default=8192)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.frozen == args.trainable:
        parser.error("choose exactly one of --frozen or --trainable")

    dtype = torch.bfloat16
    x = torch.randn(args.M, args.K, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(args.N, args.K, device="cuda", dtype=dtype)

    if args.frozen:
        weight.requires_grad_(False)
        wq_f, ws_f = _quantize_weight_for_forward(weight)
        wq_dx, ws_dx = _quantize_weight_for_dx(weight)
        base = nn.Linear(args.K, args.N, bias=False, device="cuda", dtype=dtype)
        base.weight.data.copy_(weight)
        base.weight.requires_grad_(False)
        bf16 = Base(x, base)
        int8 = Frozen(x, wq_f, ws_f, wq_dx, ws_dx)
        bf16_step = make_step(bf16, [x])
        int8_step = make_step(int8, [x])
    else:
        weight.requires_grad_(True)
        base = nn.Linear(args.K, args.N, bias=False, device="cuda", dtype=dtype)
        base.weight.data.copy_(weight)
        bf16 = Base(x, base)
        int8_weight = nn.Parameter(weight.clone())
        int8 = Trainable(x, int8_weight)
        bf16_step = make_step(bf16, [x, base.weight])
        int8_step = make_step(int8, [x, int8_weight])

    bf16_ms = timeit(bf16_step, args.iters, args.warmup)
    int8_ms = timeit(int8_step, args.iters, args.warmup)
    result = {
        "mode": "frozen" if args.frozen else "trainable",
        "shape": [args.M, args.K, args.N],
        "bf16_ms": bf16_ms,
        "int8_ms": int8_ms,
        "speedup": bf16_ms / int8_ms,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
