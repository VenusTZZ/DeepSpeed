# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Correctness/path probe for replicated-K/V reduction modes.

A tiny GPTBigCode model is trained twice on the same data: once by plain torch
(the reference) and once by DeepSpeed with AutoTP + ZeRO. The script compares
the loss sequence and reports the number of K/V collectives per step.

Run one variant per process:
  DS_KV_REDUCE_MODE is set by --variant, so use:
  torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/probe.py \
      --variant coalesced --zero-stage 1 --gas 2 --steps 3
"""

import argparse
import json
import os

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
    "defer": "auto",
    "coalesced": "coalesced",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(VARIANT_TO_KV_MODE), required=True)
    parser.add_argument("--zero-stage", type=int, default=1)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--seq", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--gas", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=1234)
    return parser.parse_args()


def build_model(args):
    import transformers

    config = transformers.GPTBigCodeConfig(vocab_size=args.vocab_size,
                                           n_positions=max(args.seq, 32),
                                           n_embd=args.hidden,
                                           n_layer=args.layers,
                                           n_head=args.heads,
                                           multi_query=True,
                                           attn_pdrop=0.0,
                                           resid_pdrop=0.0,
                                           embd_pdrop=0.0)
    config.use_cache = False
    torch.manual_seed(args.seed)
    return transformers.GPTBigCodeForCausalLM(config)


def main():
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size % args.tp == 0, (world_size, args.tp)
    get_accelerator().set_device(local_rank)
    device = get_accelerator().current_device_name()
    deepspeed.init_distributed(dist_backend=get_accelerator().communication_backend_name())
    rank = dist.get_rank()

    import deepspeed.module_inject.layers as layers_module

    loss_scale = 1.0 / args.gas
    kv_rows = 2 * (args.hidden // args.heads)
    generator = torch.Generator().manual_seed(args.data_seed)
    batches = [
        torch.randint(0, args.vocab_size, (args.micro_batch, args.seq), generator=generator).to(device)
        for _ in range(args.steps * args.gas)
    ]

    # Plain-torch reference: same initial weights, same data, same loss scaling.
    reference = build_model(args).to(device=device)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=args.lr)
    reference_losses = []
    for step in range(args.steps):
        reference_optimizer.zero_grad()
        for micro in range(args.gas):
            input_ids = batches[step * args.gas + micro]
            loss = reference(input_ids=input_ids, labels=input_ids).loss
            (loss * loss_scale).backward()
            reference_losses.append(float(loss.detach().float().cpu()))
        reference_optimizer.step()

    model = build_model(args).to(device=device)
    full_model_params = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    ds_config = {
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
    os.environ["DS_KV_REDUCE_MODE"] = VARIANT_TO_KV_MODE[args.variant]
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    local_model_params = sum(param.numel() for param in engine.module.parameters())
    coalescer = getattr(engine, "_replicated_kv_coalescer", None)

    calls = {"hook": 0, "comm": 0}
    flat_calls = {"count": 0}
    original_kv_all_reduce = layers_module._all_reduce_replicated_kv_rows

    def counting_kv_all_reduce(tensor, group=None):
        calls["hook"] += 1
        calls["comm"] += 1
        return original_kv_all_reduce(tensor, group)

    layers_module._all_reduce_replicated_kv_rows = counting_kv_all_reduce
    original_flush = None
    if coalescer is not None:
        original_flush = coalescer.flush

        def counting_flush():
            staged = bool(coalescer._staged_any)
            original_flush()
            if staged:
                flat_calls["count"] += 1

        coalescer.flush = counting_flush

    ds_losses = []
    counts_per_step = []
    try:
        for step in range(args.steps):
            for key in calls:
                calls[key] = 0
            flat_calls["count"] = 0
            for micro in range(args.gas):
                input_ids = batches[step * args.gas + micro]
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                ds_losses.append(float(loss.detach().float().cpu()))
                engine.step()
            counts_per_step.append({
                "hook": calls["hook"],
                "comm": calls["comm"],
                "flat": flat_calls["count"],
            })
    finally:
        layers_module._all_reduce_replicated_kv_rows = original_kv_all_reduce
        if coalescer is not None and original_flush is not None:
            coalescer.flush = original_flush

    if rank == 0:
        max_loss_diff = max(abs(a - b) for a, b in zip(ds_losses, reference_losses))
        result = {
            "variant": args.variant,
            "kv_reduce_mode": os.environ["DS_KV_REDUCE_MODE"],
            "zero_stage": args.zero_stage,
            "tp": args.tp,
            "world_size": world_size,
            "gas": args.gas,
            "steps": args.steps,
            "layers": args.layers,
            "hidden": args.hidden,
            "heads": args.heads,
            "vocab_size": args.vocab_size,
            "seq": args.seq,
            "full_model_params": full_model_params,
            "local_model_params": local_model_params,
            "kv_rows": kv_rows,
            "coalescer": coalescer is not None,
            "coalesced_allowed":
            bool(engine._coalesced_kv_allowed()) if hasattr(engine, "_coalesced_kv_allowed") else None,
            "use_grad_accum_attribute": bool(getattr(engine.optimizer, "use_grad_accum_attribute", True)),
            "counts_per_step": counts_per_step,
            "ds_losses": ds_losses,
            "ref_losses": reference_losses,
            "max_loss_diff": max_loss_diff,
        }
        print("KV_PROBE " + json.dumps(result, sort_keys=True), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
