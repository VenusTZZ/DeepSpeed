# Replicated K/V reduction benchmarks

Portable benchmarks for the three replicated-K/V reduction modes:

| Mode | Variant | Behavior |
| --- | --- | --- |
| per-micro | `baseline` | Each micro-batch reduces the replicated K/V rows (#8962 path) |
| deferred | `defer` | Reduce once at the accumulation boundary (#9064; ZeRO 0/1) |
| coalesced | `coalesced` | One flat K/V all-reduce per micro-batch (`exp/kv-coalesced`) |
| upper bound | `skip` | No K/V all-reduce; wrong results, timing upper bound only |

The scripts use `get_accelerator()` and `deepspeed.comm`, so the same commands run on CUDA and NPU.

## Requirements

- Checkout `exp/kv-coalesced` for `coalesced`; `baseline`/`defer` also work on the PR branch.
- 4 ranks, `torchrun --standalone --nproc_per_node=4`.
- The model is GPTBigCode MQA, `vocab_size=1024` by default. The reported `local_model_params` is the per-rank count after AutoTP=4 (24 layers -> 268.8M/rank); `full_model_params` is the unsharded count.

## End-to-end benchmark

24-layer main configuration, GAS 8:

```bash
torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_e2e.py \
  --variant baseline --zero-stage 1 --gas 8 --layers 24 --hidden 2048 --heads 16 \
  --seq 1024 --warmup 3 --steps 10 --out results/baseline_gas8.json

torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_e2e.py \
  --variant coalesced --zero-stage 1 --gas 8 --layers 24 --hidden 2048 --heads 16 \
  --seq 1024 --warmup 3 --steps 10 --out results/coalesced_gas8.json

torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_e2e.py \
  --variant defer --zero-stage 1 --gas 8 --layers 24 --hidden 2048 --heads 16 \
  --seq 1024 --warmup 3 --steps 10 --out results/defer_gas8.json
```

For GAS 32 and 64 use `--warmup 2 --steps 3` to keep the sweep cheap, then repeat the three runs with the order reversed. The benchmark reports `step_ms_p50`, `step_ms_p95`, `tokens_per_s`, `local_model_params`, and the K/V call counts.

The A100 reference table used `--optimizer-type adamw` (default); use `--optimizer-type adam` only when comparing against the older NPU Adam runs.

### Model-size matrix

Use GAS 8/32/64 and the same script. The small/large pair keeps hidden/heads fixed so the layer count isolates the number of K/V collectives:

| Arm | Arguments | `local_model_params` |
| --- | --- | ---: |
| small | `--layers 8 --hidden 2048 --heads 16` | 92.4M |
| main | `--layers 24 --hidden 2048 --heads 16` | 268.8M |
| large | `--layers 48 --hidden 2048 --heads 16` | 533.4M |

The 4-layer/hidden-4096 case (`--layers 4 --hidden 4096 --heads 32`, 180.5M/rank) is an optional negative control: K/V communication is small relative to compute, so deferred/coalesced gains should shrink.

### Expected K/V counts per step

For `L` layers and GAS `G`:

| Variant | K/V collectives per step |
| --- | ---: |
| baseline | `2 * L * G` (weight + bias for each layer, each micro-batch) |
| coalesced | `G` flat all-reduces |
| defer | `2 * L` at the boundary |
| skip | 0 |

For 24 layers and GAS 8: baseline 384, coalesced 8, defer 48. For 48 layers and GAS 8: baseline 768, coalesced 8, defer 96. The script's `kv_comm_calls_per_step` and `kv_flat_calls_per_step` fields report what actually ran.

## Pure communication microbench

```bash
torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/bench_comm.py \
  --gas-list 8,32,64 --warmup 5 --iters 20
```

This isolates the K/V all-reduce shapes without model compute. On A100 the deferred total is flat in GAS; on NPU the small-collective latency is much higher, so the coalesced/deferred crossover moves to a larger GAS.

## Correctness/path probe

```bash
torchrun --standalone --nproc_per_node=4 tests/benchmarks/kv_reduce/probe.py \
  --variant baseline --zero-stage 1 --gas 2 --steps 3
```

Repeat with `--variant defer` and `--variant coalesced`. The probe compares the loss sequence against plain torch and prints `max_loss_diff` plus the per-step K/V counts. It is a path check, not a performance measurement.

## NPU note

`exp/kv-coalesced` implements coalescing in the pre-accumulate tensor hook. On NPU ZeRO-1 that hook is skipped (only `post_accumulate_hook` runs), so `coalesced` silently falls back to per-micro and `kv_flat_calls_per_step` is 0. The post-accumulate fallback used for the NPU experiments is kept outside this benchmark directory; without it, use only `baseline`/`defer` on NPU. On CUDA both hook forms are exercised by the existing implementation, so `coalesced` works on A100.

Do not compare absolute step times across CUDA and NPU. Compare the K/V call counts, the same `local_model_params`, and the relative ordering of baseline/coalesced/defer.
