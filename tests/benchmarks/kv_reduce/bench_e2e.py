# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Benchmark replicated-K/V reduction modes on a GPTBigCode MQA model.

Modes:
  baseline   per-micro-batch K/V all-reduce (the #8962 behavior)
  skip       no K/V all-reduce (wrong results; performance upper bound)
  defer      reduce once at the accumulation boundary (#9064; ZeRO 0/1)
  coalesced  one flat K/V all-reduce per micro-batch (exp/kv-coalesced)

The script uses the accelerator abstraction and deepspeed.comm, so the same
command runs on CUDA and NPU. It must be run from a checkout of exp/kv-coalesced
for the coalesced mode; baseline/defer also work on the PR branch.

Example:
  torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_e2e.py \
      --variant coalesced --zero-stage 1 --gas 8 --layers 24 --hidden 2048 \
      --heads 16 --seq 1024 --warmup 3 --steps 10 --out coalesced_gas8.json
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

VARIANT_TO_KV_MODE = {
    "baseline": "per_micro",
    "skip": "per_micro",
    "defer": "auto",
    "coalesced": "coalesced",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(VARIANT_TO_KV_MODE), required=True)
    parser.add_argument("--zero-stage", type=int, default=1)
    parser.add_argument("--gas", type=int, default=8)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--optimizer-type", choices=["adamw", "adam"], default="adamw")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=1234)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def build_optimizer(args, model):
    if args.optimizer_type == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    return torch.optim.Adam(model.parameters(), lr=args.lr)


def main():
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size % args.tp == 0, (world_size, args.tp)
    dp = world_size // args.tp

    get_accelerator().set_device(local_rank)
    device = get_accelerator().current_device_name()
    deepspeed.init_distributed(dist_backend=get_accelerator().communication_backend_name())
    rank = dist.get_rank()

    import transformers
    from deepspeed.module_inject import layers as layers_module

    torch.manual_seed(args.seed)
    config = transformers.GPTBigCodeConfig(vocab_size=args.vocab_size,
                                           n_positions=max(args.seq, 1024),
                                           n_embd=args.hidden,
                                           n_layer=args.layers,
                                           n_head=args.heads,
                                           multi_query=True,
                                           attn_pdrop=0.0,
                                           resid_pdrop=0.0,
                                           embd_pdrop=0.0)
    model = transformers.GPTBigCodeForCausalLM(config)
    full_model_params = sum(param.numel() for param in model.parameters())
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    model = model.to(dtype=dtype, device=device)
    optimizer = build_optimizer(args, model)

    ds_config = {
        # DeepSpeed checks this against world_size even when the world is split
        # into tensor-parallel groups, so use world_size rather than dp.
        "train_batch_size": args.micro_batch * args.gas * world_size,
        "train_micro_batch_size_per_gpu": args.micro_batch,
        "gradient_accumulation_steps": args.gas,
        "gradient_clipping": 0.0,
        "zero_allow_untested_optimizer": True,
        "tensor_parallel": {
            "autotp_size": args.tp,
        },
        "zero_optimization": {
            "stage": args.zero_stage,
        },
        "steps_per_print": 100000000,
        "wall_clock_breakdown": False,
    }
    if args.dtype == "bf16":
        ds_config["bf16"] = {"enabled": True}
    else:
        ds_config["fp16"] = {"enabled": True, "initial_scale_power": 8}

    # baseline/skip/defer also work on the PR branch; coalesced needs this branch.
    os.environ["DS_KV_REDUCE_MODE"] = VARIANT_TO_KV_MODE[args.variant]
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    local_model_params = sum(param.numel() for param in engine.module.parameters())
    coalescer = getattr(engine, "_replicated_kv_coalescer", None)

    # Count the K/V collectives. The coalescer uses its own flat all-reduce, so
    # count flush calls separately from _all_reduce_replicated_kv_rows.
    calls = {"hook": 0, "comm": 0}
    original_kv_all_reduce = layers_module._all_reduce_replicated_kv_rows

    def counting_kv_all_reduce(tensor, group=None):
        calls["hook"] += 1
        if args.variant == "skip":
            return tensor
        calls["comm"] += 1
        return original_kv_all_reduce(tensor, group)

    layers_module._all_reduce_replicated_kv_rows = counting_kv_all_reduce
    flat_calls = {"count": 0}
    original_flush = None
    if coalescer is not None:
        original_flush = coalescer.flush

        def counting_flush():
            staged = bool(coalescer._staged_any)
            original_flush()
            if staged:
                flat_calls["count"] += 1

        coalescer.flush = counting_flush

    generator = torch.Generator().manual_seed(args.data_seed)
    inputs = [
        torch.randint(0, args.vocab_size, (args.micro_batch, args.seq), generator=generator).to(device)
        for _ in range(args.gas)
    ]

    try:
        # One diagnostic step: count the actual K/V collectives before timing.
        for input_ids in inputs:
            loss = engine(input_ids=input_ids, labels=input_ids).loss
            engine.backward(loss)
            engine.step()
        get_accelerator().synchronize()
        diagnostic = {
            "hook": calls["hook"],
            "comm": calls["comm"],
            "flat": flat_calls["count"],
        }

        # Keep the skip arm's no-op during timing; restore the real path otherwise.
        layers_module._all_reduce_replicated_kv_rows = original_kv_all_reduce
        if args.variant == "skip":
            layers_module._all_reduce_replicated_kv_rows = lambda tensor, group=None: tensor
        if coalescer is not None:
            coalescer.flush = original_flush

        def run_step():
            start = time.perf_counter()
            for input_ids in inputs:
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                engine.step()
            get_accelerator().synchronize()
            return time.perf_counter() - start

        for _ in range(args.warmup):
            run_step()
        step_times = sorted(run_step() for _ in range(args.steps))
        p50 = statistics.median(step_times)
        p95 = step_times[min(len(step_times) - 1, int(0.95 * (len(step_times) - 1)))]
        tokens_per_s = (args.micro_batch * args.seq * args.gas * dp) / p50

        if rank == 0:
            result = {
                "variant": args.variant,
                "kv_reduce_mode": os.environ["DS_KV_REDUCE_MODE"],
                "zero_stage": args.zero_stage,
                "tp": args.tp,
                "dp": dp,
                "gas": args.gas,
                "layers": args.layers,
                "hidden": args.hidden,
                "heads": args.heads,
                "vocab_size": args.vocab_size,
                "seq": args.seq,
                "micro_batch": args.micro_batch,
                "dtype": args.dtype,
                "optimizer_type": args.optimizer_type,
                "world_size": world_size,
                "full_model_params": full_model_params,
                "local_model_params": local_model_params,
                "coalescer": coalescer is not None,
                "coalesced_allowed":
                bool(engine._coalesced_kv_allowed()) if hasattr(engine, "_coalesced_kv_allowed") else None,
                "use_grad_accum_attribute": bool(getattr(engine.optimizer, "use_grad_accum_attribute", True)),
                "kv_hook_calls_per_step": diagnostic["hook"],
                "kv_comm_calls_per_step": diagnostic["comm"] + diagnostic["flat"],
                "kv_flat_calls_per_step": diagnostic["flat"],
                "step_ms_p50": p50 * 1e3,
                "step_ms_p95": p95 * 1e3,
                "tokens_per_s": tokens_per_s,
                "step_ms_samples": [value * 1e3 for value in step_times],
            }
            print("BENCH_RESULT " + json.dumps(result, sort_keys=True), flush=True)
            if args.out:
                out_dir = os.path.dirname(os.path.abspath(args.out))
                os.makedirs(out_dir, exist_ok=True)
                with open(args.out, "w") as handle:
                    json.dump(result, handle, indent=2)
    finally:
        layers_module._all_reduce_replicated_kv_rows = original_kv_all_reduce
        if coalescer is not None and original_flush is not None:
            coalescer.flush = original_flush
        engine.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
