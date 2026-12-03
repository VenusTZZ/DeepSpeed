# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Pure all-reduce microbench for replicated K/V shapes.

24 layers x (weight 256x2048 + bias 256) bf16 = 25,178,112 bytes per micro-batch.

Modes:
  baseline   per micro-batch, 48 small all-reduces (#8962 path)
  coalesced  per micro-batch, one flat all-reduce (exp/kv-coalesced)
  deferred   48 small all-reduces once per accumulation window (#9064)

The script uses deepspeed.comm and the accelerator abstraction, so the same
command runs on CUDA and NPU.

Example:
  torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_comm.py \
      --gas-list 8,32 --warmup 5 --iters 20
"""

import argparse
import json
import os
import statistics
import time

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--kv-rows", type=int, default=256)
    parser.add_argument("--gas-list", type=str, default="8,32,64")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def time_step(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    get_accelerator().synchronize()
    times = []
    for _ in range(iters):
        get_accelerator().synchronize()
        start = time.perf_counter()
        fn()
        get_accelerator().synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def main():
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    get_accelerator().set_device(local_rank)
    device = get_accelerator().current_device_name()
    deepspeed.init_distributed(dist_backend=get_accelerator().communication_backend_name())
    rank = dist.get_rank()

    weights = [
        torch.ones((args.kv_rows, args.hidden), dtype=torch.bfloat16, device=device) for _ in range(args.layers)
    ]
    biases = [torch.ones((args.kv_rows, ), dtype=torch.bfloat16, device=device) for _ in range(args.layers)]
    small_tensors = []
    for weight, bias in zip(weights, biases):
        small_tensors.extend([weight, bias])

    flat_numel = args.layers * (args.kv_rows * args.hidden + args.kv_rows)
    flat = torch.ones(flat_numel, dtype=torch.bfloat16, device=device)
    flat_bytes = flat.numel() * flat.element_size()

    def baseline(gas):

        def run():
            for _ in range(gas):
                for tensor in small_tensors:
                    dist.all_reduce(tensor)

        return run

    def coalesced(gas):

        def run():
            for _ in range(gas):
                dist.all_reduce(flat)

        return run

    def deferred(gas):
        del gas  # deferred is independent of the micro-batch count

        def run():
            for tensor in small_tensors:
                dist.all_reduce(tensor)

        return run

    if rank == 0:
        print(
            f"world={dist.get_world_size()} layers={args.layers} hidden={args.hidden} "
            f"kv_rows={args.kv_rows} flat_mib={flat_bytes / (1024 * 1024):.2f}",
            flush=True)

    for gas in [int(item) for item in args.gas_list.split(",") if item.strip()]:
        for mode, factory in (("baseline", baseline), ("coalesced", coalesced), ("deferred", deferred)):
            stats = time_step(factory(gas), args.warmup, args.iters)
            if rank == 0:
                result = {"gas": gas, "mode": mode, **stats}
                print("KV_COMM " + json.dumps(result, sort_keys=True), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
