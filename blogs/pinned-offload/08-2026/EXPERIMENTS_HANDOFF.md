# Handoff — Pin-memory DSE harnesses and blog experiments

**Audience:** agent owning DeepSpeedExamples benches and collecting numbers.\
**Do not** draft or rewrite [`BLOG_PLAN.md`](BLOG_PLAN.md) or `blogs/pinned-offload/08-2026/README.md`. Return JSON/tables/repro commands to the blog owner.

The activation checkpoint workload is `activation_offload/bench.py --offload-optimizer --act-mem-opt` with async on. Pin on/off moves the activation pool and the ZeRO-2 optimizer host buffers together. GPU-AdamW-only and `--no-act-mem-opt` arms are not this workload.

**GitHub account:** `sfc-gh-truwase` (fork + PRs).\
**DeepSpeed:** `deepspeedai/DeepSpeed` `master` (pin routing already merged: #8256, #8257, #8258, #8332, #8283).\
**Examples:** `deepspeedai/DeepSpeedExamples`.

---

## NaN filter (required before citing any run)

A run whose loss or gradient contains NaN or Infinity is not a valid result, even if the process exits 0 and prints timings. Before citing a job, scan its log:

```bash
grep -v THPSAMPLE autorun/logs/job-<ID>.log | grep -c -E '\bNaN\b|Infinity'
```

The count must be 0. A nonzero count means the job is withdrawn: do not cite its timings, speedups, peak memory, or losses, and do not cite its job ID in docs. Keep the logs. Archive its job script under `autorun/nan_affected/`. The affected job list is `autorun/nan_affected/nan_jobs.txt`.

Background: until 2026-11-06 the bench built model weights from uninitialized memory (`no_init_weights()` with no fill), which produced sporadic NaN losses. `build_hf_causal_lm` in `DeepSpeedExamples/benchmarks/cpu_offload/common.py` now fills weights with a fixed seed. Losses from runs before that date are not meaningful, and their timings need a re-run before they are cited.


## 0. Where the code is

| Item | Location |
|------|----------|
| Local clone | `/home/tangzizhao/workspace/DeepspeedExample` (inside the DeepSpeed workspace; gitignored there) |
| Branch | `pin-memory-experiments-npu` |
| Remotes | `origin` = `VenusTZZ/DeepSpeedExamples`; `sfc-gh-truwase` = review fork |
| PR status | PR #3 (https://github.com/sfc-gh-truwase/DeepSpeedExamples/pull/3), head `pin-memory-experiments-npu`; includes the Ascend NPU scripts and compact copy-benchmark JSON records under `benchmarks/cpu_offload/results_blog/ascend_910b/`. #1015 (https://github.com/deepspeedai/DeepSpeedExamples/pull/1015) was a folder-split refactor merged 2026-09-30. |
| Harness root | `benchmarks/cpu_offload/` |

HF `--model`, `--offload-optimizer`, `--act-mem-opt`, and offload-size reporting live in this nested clone and are published on `VenusTZZ/DeepSpeedExamples` branch `pin-memory-experiments-npu` (PR #3) — #1015 is already merged, do not try to reuse or reopen it.

---

## 1. Harnesses

Subfolders + `common.py` (subprocess arms, `ARMRESULT` / `DRIVERRESULT`):

| Path | Role |
|------|------|
| `model_tensor_offload/bench.py` | Required e2e: ZeRO CPU offload pin on/off. `--zero-stage 3` default; `1`/`2` optimizer-only. Also now supports `--act-mem-opt`/`--tiled-mlp`/`--gradient-checkpointing` (ported from `activation_offload/bench.py`'s wiring into `common.py`, default off) — see "H200 model-tensor offload + act-mem-opt" below. |
| `activation_offload/bench.py` | Activation checkpoint workload: `CheckpointHiddenStatesOffload`, `use_pin_memory` on/off, **`use_streams=True`**, HF `--model`, `--offload-optimizer --act-mem-opt`. |
| `h2d_d2h/bench.py` | Supporting GB/s: pageable, torch, native-unregistered, native-registered. `--skip-native-register` on XPU. Requires DSE `48de051`+ (writes host buffers before timing; reports THP coverage). Follow §2a for every SKU. |
| `zero3_offload_bench.py` | Compat shim → model-tensor `--zero-stage 3` |
| `saved_activation_offload/bench.py` | **Peer publish application (3)** ([`SAVED_ACTIVATION_OFFLOAD_PLAN.md`](SAVED_ACTIVATION_OFFLOAD_PLAN.md)): credit-bounded saved-tensor offload over the whole decoder layer, **no rematerialization**. Published command: `--offload-optimizer --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2` (ZeRO-2 CPU AdamW; parameters stay on GPU; optimizer `pin_memory` follows the pin arm). Pass `--prefetch 2` explicitly: the bench default became 1 in `231034a` (2026-10-18), after the published rows were collected. H200 blocks publish: pin T/F, seq 8K–64K. Settings are justified in `BLOG_PLAN.md` (“Saved-activation settings, as measured”). Accelerator-agnostic via DeepSpeed’s accelerator abstraction (runs on CUDA, XPU, and Ascend NPU). Momentum-free SGD is diagnostic only. B60 is required. |

Pinned model-tensor arm: `DS_PIN_MEMORY_BACKEND=native`, `DS_PIN_MEMORY_REGISTER_DEVICE=1`. `--ablate-register` is CUDA-only inset, not the pin-vs-pageable story.

Native `mlock` needs `ulimit -l`.

Activation checkpoint pin/pageable toggles **both** the activation pool and ZeRO-2 optimizer host buffers. Label it a combined CPU-offload training workload, not an activation-copy-only ablation.

---

## 2. Experiments to collect

**Hardware (required):** **Intel Arc Pro B60** (stock PyTorch `xpu`, not IPEX), one high-end CUDA PCIe (H200), **Ascend 910B**. GH200 and GB200 are optional.

**Models (required for published e2e):** Hugging Face **Qwen3** (dense `Qwen3ForCausalLM`). **Qwen3.5 is also required** (per `BLOG_PLAN.md`, 2026-10-18), always on its own chart. Instantiation may be config + random weights. Do **not** ship synthetic-only e2e. If a Qwen3.5 figure is included, do **not** plot it against Qwen3-8B as a size twin.

| SKU | Qwen3 (required) | Qwen3.5 (required, own chart) |
|-----|-------|---------|
| Intel Arc Pro B60 | `Qwen/Qwen3-0.6B` if host RAM is under ~48 GB, else `Qwen/Qwen3-1.7B` | `Qwen/Qwen3.5-0.8B` or `Qwen/Qwen3.5-2B` |
| High-end CUDA | `Qwen/Qwen3-8B` | `Qwen/Qwen3.5-9B` |
| Ascend 910B (64 GB HBM per die) | `Qwen/Qwen3-4B`, batch 1 (single device: model-tensor 6K, activation 128K, saved 12K; 8-die optimizer: Qwen3-14B 8K) | Qwen3.5-4B (single device: 4K, 72K, 12K; 8-die optimizer: Qwen3.5-9B 24K) |
| GH200 (`galleon` GPU0) | Qwen3-8B, batch 1, seq 8192/16384/32768 for activation checkpoint and saved-activation. Model-tensor not yet run | optional |

H200 model-tensor used `deepspeed.zero.Init` (not the ~27 bytes/param no-Init planning figure). Measured CPU-resident offload: 8B 137.31 GB, 9B 150.10 GB. For B60 without `zero.Init`, plan ~27 bytes/param or use `zero.Init`. Raise `ulimit -l`.

**Qwen3.5 software:** Transformers that registers `qwen3_5` (newer than 4.57.6 on some boxes). Prefer **text-only** `from_config`. Log transformers version. No MoE/FP8. **Update (2026-10-16, `job-20261016T162911Z`):** liger-kernel `0.8.4` (torch214 env rebuild) now does attach to `qwen3_5_text` -- `apply_liger_kernel_to_qwen3_5` accepts `fused_linear_cross_entropy` (confirmed via `inspect.signature` in the job's VERIFY step), so the activation checkpoint workload gets the same `liger_qwen3_5` + `liger_fused_linear_ce` recipe as Qwen3-8B's `liger_qwen3` + `liger_fused_linear_ce`, not the TiledMLP + `TiledFusedLogitsLoss` fallback described below (stale as of liger-kernel 0.6.1/0.8.3).

**Still open:** XPU native pin may fail on B60 (named limitation). ZeRO-3 unpinned param-buffer validity unverified.

**Required rows**

1. Model-tensor: `python model_tensor_offload/bench.py --model Qwen/...` unpinned vs pinned on B60, H200, and Ascend 910B (GH200 optional). Synthetic `--hidden/--layers` is **smoke only**. B60: no `--ablate-register`. Ascend published models are Qwen3-4B and Qwen3.5-4B on one device, plus Qwen3-14B / Qwen3.5-9B for the 8-die optimizer rows.
2. Activation checkpoint workload: `python activation_offload/bench.py --model Qwen/Qwen3-... --offload-optimizer --act-mem-opt` pageable vs pinned, async on. Pitch: **longest demonstrated sequence length**. If B60 cannot run the engine, **named limitation** (commit + error) — do not invent numbers; still run Qwen3 model-tensor + H2D/D2H on B60. Do not label synthetic bars as Qwen.
3. H2D/D2H: `python h2d_d2h/bench.py` on H200, Ascend 910B, and GH200; B60 with `--skip-native-register`. No HF model. Pageable vs pinned is the story; Torch vs native-registered is a CUDA parity inset. Ascend’s measured arm is native-registered vs pageable. Keep GH200 and Ascend off the H200 GB/s chart. **Follow §2a**: written host buffers (never `--no-touch`), NUMA-bound plus unbound runs, recorded THP mode and page backing; optional 4K-vs-2M page-size arms.
4. Saved-activation offload (peer publish application; H200 is required, GH200 optional): `python saved_activation_offload/bench.py --model Qwen/Qwen3-8B --offload-optimizer --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2` on H200, pin T/F, seq 8K/16K/32K/64K (add `--discover-calib-seqs 4096 8192` at seq ≥32K). GH200 was measured at `N=2`; keep that label and do not copy the H200 ratio. ZeRO-2 CPU AdamW; pin toggles activation buffers and optimizer host buffers. Qwen3.5-9B is required (own chart). The script is accelerator-agnostic (DeepSpeed accelerator abstraction). B60 is required: Qwen3 (same ID as B60 model-tensor), batch 1, seq 2048, same flags, pin T/F; Qwen3.5-0.8B/2B own chart; named limitation (commit + error) only if it actually fails on XPU. Ascend 910B is required and collected (single device Qwen3-4B 12K and Qwen3.5-4B 12K; 8-die Qwen3-4B/Qwen3.5-4B 8K; 910B4 historical: Qwen3-4B seq 2048, 1.14×). Full details in `SAVED_ACTIVATION_OFFLOAD_PLAN.md` §10.
5. Ascend 910B (required; current rows collected): single device model-tensor Qwen3-4B 6K and Qwen3.5-4B 4K, activation checkpoint Qwen3-4B 128K packed 4K and Qwen3.5-4B 72K dense, saved-activation 12K for both; 8 NPU dies optimizer Qwen3-14B 8K and Qwen3.5-9B 24K, activation 4B 76K/64K, saved 4B 8K; H2D/D2H native-registered vs pageable at 256 MiB. The 910B4 rows below are historical.
6. GH200 (`ds-pin-Xinyu-experiment.pdf`, `galleon` GPU0, node 0, Examples `5b16fe4`, October 2026): H2D/D2H, activation checkpoint, and saved-activation are measured. Model-tensor is not in the PDF; GH200 is optional so it does not block. Do not copy PCIe or H200 numbers. The PDF’s DeepNVMe figure is out of scope.
7. **Ascend 910B and B60 placement, threads, and multi-device (required, user 2026-11-13).** See §2b for the reference set, shape rules, harness status, and per-cell rules. Match the H200 set before publishing. Single device: one unbound arm per workload next to the launcher-bound runs (same job; see item 10), recording `numa_balancing`. Multiple devices, all in one host: (a) optimizer offload, pin × launch (unbound, per-rank `numactl`, `deepspeed --bind_cores_to_rank`, torchrun `--numa-binding=node` where supported) × `OMP_NUM_THREADS` (1 vs cores per rank), with models sized so device AdamW does not fit or barely fits; (b) activation checkpoint offload with the optimizer on the device: capacity wall (checkpointing only vs `cpu_checkpointing`), then pin × placement at a length where checkpointing alone does not fit; (c) saved-activation offload with the optimizer on the device: capacity wall (no checkpointing vs offload), then pin × placement inside the window. Harnesses: `activation_offload/bench_8gpu.py --numa_bind`, `saved_activation_offload/bench.py` under torchrun with `numa_bind_rank.sh`. Qwen3 and Qwen3.5, 10 timed steps, 1 warmup, NaN filter.
8. **Collected (`job-20261113T151443Z`).** Pageable / pinned means: Qwen3-32B torchrun unbound one thread 28.83 / 17.18 s, `torchrun_node` one thread 32.52 / 17.12, `torchrun_node` 12 threads 18.13 / 9.75, `ds_bind_cores` 15.35 / 9.71; Qwen3.5-27B 22.82 / 14.06, 21.33 / 13.87, 14.44 / 8.01, 12.61 / 7.97. torchrun's binding alone does not help (0.89×, 1.07×); with 12 threads it ties DeepSpeed's launcher pinned but not pageable. The blog's launcher table now ties (3.07× / 3.08×, 2.83× / 2.84×). Original request: **8×H200 optimizer offload, torchrun's own binding with threads (required, user 2026-11-13).** The blog's launcher table compares torchrun and DeepSpeed's launcher without external `numactl`. For optimizer offload the torchrun cell is missing its best launch: `--numa-binding=node` together with `OMP_NUM_THREADS=12` was never run (job `20261111T024327Z` has torchrun only unbound). Run Qwen3-32B and Qwen3.5-27B, pinned and pageable, with the same flags as `20261111T024327Z` (`bench_8gpu.py --nproc 8 --zero2_offload --cpu_optimizer AdamW --fused_ce --tiled_mlp_shards 4 --mbs 1 --gas 1 --modes gc --seqlens 4096 --packed_seq --pack_lens 4096 --packed_tiled_remat_budget 0 --warmup 1 --iters 10`, native pin backend) and these launches in one job: `--numa_bind torchrun_node` with `OMP_NUM_THREADS=12`; `--numa_bind torchrun_node` with the default one thread; `--numa_bind none` with the default one thread (baseline); `--numa_bind ds_bind_cores` (reference). Two repeats each; verify `OMP_NUM_THREADS` and CPU affinity per rank from the `[affinity]` lines. Report per-arm step times. The blog's torchrun optimizer-offload cells (currently 1.70× and 1.62×, default threads) become the best of these torchrun launches over the baseline; existing reference without binding: unbound with 12 threads, 9.82 s and 8.90 s pinned.
9. **Collected (`job-20261113T151443Z`, after the `LOCAL_RANK` fix in DSE `c037432`; 162/162 rows ok).** Pinned H2D / D2H per GPU with all eight copying: torchrun unbound 27.92 / 21.22 GB/s, `torchrun --numa-binding=node` 28.00 / 26.30, `deepspeed --bind_cores_to_rank` 27.91 / 26.18; pageable 8.53 / 13.69, 8.62 / 15.03, 8.57 / 15.00. Unbound pinned D2H is 19% below the launcher-bound runs (17% in the `numactl` job). Both launchers' bindings match per-rank `numactl` within 0.4 GB/s. Original request: **8×H200 host-device copies under the launchers (required, user 2026-11-13).** Multi-device results must use each launcher's own binding, not external `numactl`. Job `20261113T091012Z` bound its eight copy processes with `numa_bind_rank.sh` (per-rank `numactl`), so its all-GPU bound cells are placeholders. First fix the harness: `h2d_d2h/bench.py` always calls `accelerator.set_device(0)`, so under a launcher every rank would copy to GPU 0; select the device from `LOCAL_RANK` (default 0, so single-process runs are unchanged). Then, in one job, run all eight GPUs copying at once under: torchrun unbound (`torchrun --standalone --nproc_per_node=8`); `torchrun --numa-binding=node`; and `deepspeed --num_gpus=8 --bind_cores_to_rank --no_local_rank`. Each with `--arm pageable --iters 800` and `--arm native-registered --iters 4000`, `--sizes-mib 256 --warmup 20`, median of 3 runs, plus the one-GPU baseline on GPU0 in the same job. Verify each rank's device, CPU list, and memory policy (`numactl --show` or `/proc/self/status`). Report H2D and D2H GB/s per GPU and total, per launch. The blog's all-devices copy column and the "unbound pinned D2H 17% slower than bound" sentence switch to DeepSpeed's launcher binding; report torchrun's binding alongside.
10. **H200 collected (`job-20261113T215205Z`); Ascend 910B collected (see section 2b); B60 still open.** One process on GPU0 per launch via `autorun/launch_shim.sh` (the launcher starts the shim with `--no-python`/`--no_python`; the shim drops rendezvous variables and logs `[launchprobe]` placement, so every harness runs its unchanged single-GPU path). Pin speedup, unbound / torchrun `--numa-binding=node` (OMP 48) / `deepspeed --bind_cores_to_rank --bind_core_list=0-47` / `numactl` reference: model-tensor Qwen3-8B 3.03 / 3.08 / 2.73 / 2.76×, Qwen3.5-9B 2.93 / 2.97 / 2.78 / 2.80×; activation checkpoint 256K 1.24 / 1.32 / 1.15 / 1.15×, 1.48 / 1.31 / 1.15 / 1.15×; saved-activation 64K 4.76 / 3.75 / 2.74 / 2.72×, 5.89 / 5.94 / 3.79 / 3.80×; copies 256 MiB H2D / D2H 5.44 / 3.41, 5.42 / 3.23, 5.35 / 3.12, 5.55 / 3.23×. 88/88 runs placement-verified, finite losses. Original request: **Single-device results under the launchers (required, user 2026-11-13).** Single-device rows must also use launcher binding instead of external `numactl`. Rerun every single-device pinned-versus-pageable row on H200 (model-tensor, activation checkpoint at 256K, saved-activation at 64K, Qwen3 and Qwen3.5, and the one-GPU copy benchmark), and collect Ascend and B60 the same way (§2b). Each row needs four launches of one process on device 0, pinned and pageable, in one job: (a) unbound, no launcher (the existing baseline shape); (b) `torchrun --standalone --nproc_per_node=1 --numa-binding=node`; (c) `deepspeed --num_gpus=1 --bind_cores_to_rank --bind_core_list=<physical cores of the device's NUMA node> --no_local_rank`; (d) the current `numactl --cpunodebind=<n> --preferred=<n>` as an unpublished reference that ties the new rows to the old ones. Two launcher pitfalls: with one rank, `--bind_cores_to_rank` alone gives that rank every core on both sockets and then sets no memory binding, so `--bind_core_list` must name only the device's node (on H200, node 0's physical cores 0-47; check with `lscpu`); and torchrun defaults `OMP_NUM_THREADS` to 1, which starves CPU Adam in the rows that offload the optimizer, so set it to the node's physical core count, the same count DeepSpeed's launcher sets. Harness notes: `activation_offload/bench_8gpu.py --nproc 1` runs without torchrun, so launch it under (b) and (c) directly or extend `--numa_bind` to single-process runs; `h2d_d2h/bench.py` needs the `LOCAL_RANK` device fix from item 9 only for multi-device runs. Verify each run's CPU list, memory policy, and `OMP_NUM_THREADS` from the bench's `[affinity]` line. Report step times per launch; the blog's single-device speedups become pinned versus pageable under DeepSpeed's launcher binding, with torchrun's reported alongside.
11. **Locked host memory by pinning backend, 8×H200 (optional, report only; user 2026-11-13).** Measures what exact-size allocation and eager unpin save on real offload buffers; the blog does not cite it, so it does not block publishing. Run Qwen3-32B optimizer offload with the item 8 flags under `--numa_bind ds_bind_cores`, pinned, once with `DS_PIN_MEMORY_BACKEND=torch` and once with `DS_PIN_MEMORY_BACKEND=native`, in one job. Per rank, record: the bytes DeepSpeed requested to pin (DeepSpeed's pinned-memory tracker); the bytes actually locked at steady state and at peak, from PyTorch's host-allocator statistics (`host_memory_stats()`, reserved and allocated) for Torch and from `VmLck` in `/proc/<pid>/status` for native (driver-pinned pages from the Torch path may not show in `VmLck`, so do not compare `VmLck` across backends); and step time, to confirm the backends tie. Optionally repeat on Qwen3-8B saved-activation offload at 16K per GPU, and record locked bytes before and after its host buffer pool closes (the pool reuses buffers by shape across steps and calls `unpin_memory()` on all of them at close), to show eager release under native versus Torch's cached blocks. Harness change needed first: `saved_activation_offload/bench.py` sets `DS_PIN_MEMORY_BACKEND=native` for both arms (line 558), so add a backend option, and log locked bytes per rank just before and after `engine.close()` (the pool unpins only there, not between steps). Report per-backend requested, locked, and locked-to-requested ratio; the long draft's Torch-versus-native section can then replace its derived 5 GiB → 8 GiB example with measured numbers.
12. **Huge pages on Ascend 910B and B60, single device (required, user 2026-11-14).** The blog may report huge pages per machine, not only as an H200 non-result, so each machine needs its own page-size result. (a) **Microbenchmark, required on both:** `h2d_d2h/bench.py` at 256 MiB, pageable and pinned arms (Ascend native-registered; B60 Torch-pinned, with `--skip-native-register`), at 4K and 2 MiB pages per §2a Rule 3, written host buffers, under DeepSpeed's launcher binding on the device's NUMA node (as in item 10), median of 3, in one job. Accept a page-size arm only if its THP coverage passes the §2a gate (≥0.90 at 2M, ≈0 at 4K, pageable and pinned buffers alike); record THP mode and the method used. (b) **End to end, conditional:** if 2M pages raise pageable bandwidth beyond run-to-run noise on a machine (the earlier Ascend microbenchmark showed a large pageable gain host to device), run that machine's published single-device rows (model-tensor, activation checkpoint, and saved-activation, Qwen3 and Qwen3.5, the item 10 shapes) at 4K and 2M, pageable and pinned, in one job, with per-process THP coverage sampled per §2a (accept only ≥0.90 at 2M). If the microbenchmark shows no gain, report it and skip (b). Binding check, both parts: record `kernel.numa_balancing`, and read `numa_hint_faults` and `numa_pages_migrated` from `/proc/vmstat` before and after the timed window (or use the §2a step probe); accept a run only if they stay flat, which shows the memory binding took the process out of automatic NUMA balancing (on the H200, balancing made 2M pages look like a speedup). Do not use torchrun's binding here: it binds cores only, so balancing stays on. Report per machine: copy GB/s per arm and page size; step time and pin speedup at each page size; and pageable at 2M against pinned at 4K, which says whether huge pages close the pin gap. Per §2a, the blog may present huge pages as an alternative to pinning only if the end-to-end pin speedup at 2M is within noise of 1.0×. **Collected on Ascend 910B (2026-11-18; historical, old 4K-dense shapes, not the current blog rows):** in the 256 MiB microbenchmark, pageable H2D rises by roughly an order of magnitude from 4 KiB to 2 MiB pages, while native-registered stays roughly flat. In the e2e sweep (10 steps, prctl per process; process-group THP coverage is high at 2 MiB for the adopted arms, while the saved-activation arm falls below the 0.90 gate and was not adopted), 2 MiB pages shorten the pageable arm by 1.5-18% but do not close the model-tensor pin gap: pin speedup at 2 MiB is about 1.1-1.2x on model-tensor, 1.00x on activation, and slightly below 1.0x on saved-activation. Pinned step times move by at most about 3%. Huge pages therefore cannot replace pinning: model-tensor still favors pinning by 1.14-1.21x at 2 MiB; activation only ties pageable and pinned, which is not a substitute; and the saved-activation 2 MiB arm fell below the 0.90 coverage gate, so it was not adopted. The older 256 MiB probe's 2 MiB pageable arm is faster than 4K; the controlled check below reproduces the gain with a written, verified buffer and ~1.0 THP coverage. The native-pin buffer is a 4 KiB allocator, so the 2 MiB pageable row is a page-size sensitivity, not a same-page pin speedup. A training step is not one H2D copy: model-tensor still favors pinning by 1.14-1.21x at 2 MiB. Treat huge pages as a pageable-bandwidth knob, not a pinning substitute.

**Copy table refresh (4 KiB main; 2 MiB page-size sensitivity).** The blog's copy table uses 4 KiB host pages for both arms, the only same-page condition, with the controlled random-buffer method: `BUFFER_MODE=random SEED=0`, pageable 800 / native-pin 4000 iterations, 20 warmup, event+wall timing, actual host buffers initialized after allocation and verified in H2D/D2H, 3 fresh-process reps, synchronized across ranks, GB/s = bytes*iters/s/1e9. Single pageable 28.31/27.97, native 117.49/44.60 GB/s (H2D/D2H, median of 3); eight pageable 11.39/11.30, native 59.50/39.39 GB/s per die (median of 3). Native/pageable: 4.2x/1.6x single, 5.2x/3.5x eight. The 2 MiB random-buffer checks (same controlled method, 3 reps, 2026-12-15; current DSE records `single_2m_random_seed0_2026-12-15.json` and `eight_2m_random_seed0_2026-12-15.json`) measured pageable 59.69/43.16 single (117.53/44.60 native) and 39.77/37.27 eight (59.72/39.39 native per die), i.e. native/pageable 1.97x/1.03x single and 1.50x/1.06x eight (the 2M pageable vs 4K pinned diagnostic). It is not used as a pin speedup because the native-pinned buffer is a 4 KiB allocator (`aclrtMallocHost`; `anon_huge=0`, `kpage=4kB`), so 2M pageable vs 4K pinned would be a cross-page comparison; it is recorded as the page-size sensitivity instead. The 100+ GB/s native rate uses the Ascend NPU pin backend (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`), implemented in DeepSpeed PR #9317 (https://github.com/deepspeedai/DeepSpeed/pull/9317); it is still DeepSpeed's own pin interface, and all single- and multi-device copies and training rows use the same 910B pin interface. On the earlier historical Ascend host the host link was PCIe; on this Ascend 910B host, the CPU and NPUs are connected by the L1 Lingqu/Unified Bus, not PCIe 5.0 x16 (the lspci/ascend-dmi PCIe x1 Gen1 entry is the management link, not the data path). The 100+ GB/s rate is therefore a mapped-host copy over the Lingqu fabric, not a PCIe link rate. The earlier 4K table (single pageable 19.04/18.76, native 42.56/42.17; eight pageable 9.17/10.85, native 40.04/38.94) mixed a 4K pageable run on chip 15 with a legacy-mlock native run on chip 7 and earlier constant/unwritten-buffer checks; those archived numbers are replaced by the controlled same-page, random-buffer, initialized and verified rows above. The 32.7 GB/s figure is the 2026-11-17/18 probe's legacy-mlock value; it is not a control here. The old '60 > pinned 32.5' comparison is not used: 59.69 is the current 2M pageable rate and 32.5 is a 4K legacy-mlock rate, so they are different page conditions.

**Superseded earlier copy measurements.** The earlier eight-die H2D measurement of 103.32 GB/s per die was superseded by a controlled rerun with synchronized ranks, initialized random buffers, and verified transfers. Under the revised protocol, the median was 59.50 GB/s per die. Because several aspects of the measurement protocol changed together, we do not attribute the difference to any single factor. The earlier single- and eight-die 4 KiB copy values (single pageable 21.63/16.20, native 116.66/44.44; eight pageable 16.73/14.72, native 103.32/38.34 GB/s per die) are kept only as historical records; the current controlled values are in the copy refresh paragraph above and the workload table below.

**Host-link evidence (public references).** The compute node is an Ascend 910B host (`dmidecode`; the device administrator confirmed this node uses the Lingqu/UnifiedBus host fabric). Huawei's [product page](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod) and [technical whitepaper v07](https://e.huawei.com/marketingcloud/pep/asset/20000001/Material/c6e81925d3cf4673a44a687d03a0d6d7/M3T1A669N1272244469801513156/Atlas%20900%20A3%20SuperPoD%20%E8%B6%85%E8%8A%82%E7%82%B9%20%E6%8A%80%E6%9C%AF%E7%99%BD%E7%9A%AE%E4%B9%A6%2007.pdf) describe the Lingqu (UnifiedBus) interconnect; the product specification gives 784 GB/s bidirectional D2D UB bandwidth (392 GB/s unidirectional per NPU module). arXiv:2506.12708 §3.3.2, "Serving Large Language Models on Huawei CloudMatrix384" (https://arxiv.org/abs/2506.12708), gives the same compute-node composition: 8 dual-die Ascend 910 NPUs, 4 Kunpeng CPUs, and 7 UB switch chips per node, with 400 Gbps RDMA per NPU. Zuo et al. (arXiv:2506.12708v2, "Serving Large Language Models on Huawei CloudMatrix384") Table 1 reports per-die, unidirectional, intra-node NPU-CPU read/write bandwidths of 151/110 GB/s (inter-node 147/107; table note: NPU-related metrics are per-die, each Ascend 910C has two dies). arXiv:2612.05370 §5.1, "Layer-first Prefix KV Cache Loading for Low-latency Inference on Huawei CloudMatrix" (https://arxiv.org/abs/2612.05370), cites these values from Zuo et al. and measures NPU-NPU only (164.4/137.6 GB/s measured vs 167/137 GB/s official). Table 1 does not state its measurement configuration (API/copy path, host allocation or registration, buffer size, number of dies/streams), so 151/110 are cited as architectural context only and not as a utilization baseline. Our node's 8 NPU boards (npu-smi NPU 0-7) x 2 dies = 16 NPU dies match the 8 dual-die NPUs. The measured 117.49 GB/s single-device H2D and 59.50 GB/s per-NPU eight-device H2D are below the Table 1 per-die NPU-CPU read figure, consistent with a mapped-host copy over the Lingqu/UB fabric rather than a PCIe 5.0 x16 link; the lspci/ascend-dmi PCIe x1 Gen1 entry is the management link.

**Ascend 910B hardware and runtime identification (2026-12-14 check).** Host `liteserver-for-vllm-ascend-00001`; the device administrator confirmed this host uses the Lingqu/UnifiedBus host fabric. This record calls the hardware `Ascend 910B` (64 GB HBM per die). Host layout and runtime:
- 8 NPU boards (NPU 0-7), each with 2 dies (`Chip 0/1`, `Chip Count 2`), 16 NPU dies total, 64 GB HBM per die; 320 CPUs, 8 NUMA nodes.
- NPU 4-7 map to Chip Logic/Phy-ID 8-15. `ASCEND_RT_VISIBLE_DEVICES=8..15` therefore selects the 8 NPU dies on NPU 4-7 (both dies of four NPU boards), not eight physical cards; the single-device rows use die 15 = NPU 7 Chip 1.
- PCI Vendor ID `0x19E5`, PCI Device ID `0xD803`, Subsystem Vendor ID `0x19E5`, Subsystem Device ID `0x3000`, Chip Count 2, Board ID `0x70`, Main Board ID `0x18`, PCB ID `B`, BOM ID `2`.
- 16 `Processing accelerators [1200]: Huawei Technologies Co., Ltd. Device [19e5:d803] (rev 20)` entries (BDFs 81:00.0, 83:00.0, ..., 9f:00.0); root ports are HiSilicon PCIe Root Port with Gen4 `[19e5:a120]` bridges (management/control path).
- CANN 9.1.0, driver 26.1.1, firmware 9.0.0.9.220; `torch 2.10.0+cpu`, `torch_npu 2.10.0.post7+git51c843b`, device_count 16.
- `dmidecode -s system-product-name` reports `Atlas 900 A3 SuperPoD Compute Node`; `lscpu` reports 4 x Kunpeng 920 7285Z (80 cores each, 320 CPUs, 8 NUMA nodes). CANN `platform_config/Ascend910_9392.ini` reports `SoC_version=Ascend910_9392` (`Short_SoC_version=Ascend910_93`) and 64 GiB HBM. The host configuration is consistent with the dual-die Ascend 910C compute-node architecture described by Zuo et al. (arXiv:2506.12708v2); no official one-to-one mapping between the `Ascend910_9392` SoC string and the 910C commercial SKU is asserted here.
To remove card/die ambiguity, this record uses `8 NPU dies` for runs on Phy-ID 8-15 (both dies of NPU 4-7); earlier `8 cards` wording is corrected accordingly.

**Constant-buffer controlled 4K/2M copy check (2026-12-11, Phy-ID 15; historical; superseded by the 2026-12-15 controlled random-buffer rows; retained at `copy/historical/single_2m_h2d_2026-12-11.json` with `buffer_mode: constant`).** Same NPU die (Phy-ID 15 = NPU 7 Chip 1, rear), node-0 binding (DeepSpeed launcher `--include localhost:15 --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank`), 256 MiB, host buffer written with 1.0, H2D copied back and compared after `torch.npu.synchronize()`, THP coverage from `/proc/self/smaps`, event timing on the current stream and wall timing after the same synchronize. `pageable` uses 800 iterations; `native-pin`/`native-reg` use 4000.

| arm | 4K event / wall | 2M event / wall | verify | THP 4K / 2M |
|---|---:|---:|---|---:|
| pageable | 18.99/21.63/21.96 / 19.09/21.65/22.02 | 59.7 / 59.7 | true | 0 / 1.008 |
| native-pin | 116.64/116.67/116.66 / 116.44-116.85 | 116.68 / 116.44 | true | 0 / 0 |
| native-reg (register on a pageable buffer) | 14.12/16.10 / 13.33/11.90 | not run | true | 0 / - |

The 2 MiB cells are one rep each (the run stopped after r1); the 4K cells are three reps. The 2 MiB pageable rate is real: the buffer is written, the H2D copy verifies, and THP coverage is ~1.0. It is faster than 4K pageable (59.7 vs 18.99-21.96), but the native-pin arm is a 4 KiB allocator, so the 2 MiB row is a page-size sensitivity, not a pin speedup. Same-page comparison: 4K pageable 21.63 vs native 116.66 H2D, and (2026-12-14 backfill) 16.20 vs 44.44 D2H. Event and wall agree and the copy verifies. The earlier 4K table's 42.56/40.04 are legacy-mlock values and are replaced; the 32.7 figure is the same probe's legacy-mlock value and is not a control. No device/date attribution is made for 32.7 vs 42.56. The 1.008 THP coverage is `AnonHugePages / Anonymous` from `smaps_rollup`; the kernel's huge-page accounting can exceed the base-page `Anonymous` count by a fraction of a percent (here 0.8%), so it is not more than 100% physical coverage.

**Copy-path provenance (2026-12-15 check).** The 117.49/44.60 GB/s single-device and 59.50/39.39 GB/s per-die eight-die native rates are from the independent 256 MiB controlled copy microbenchmark (`npu_bench/copy_wall_npu.py`; 4 KiB pages, random buffers, 800/4000 iterations, event+wall, verified, 3 reps), not from E2E step times. The Ascend native-pin rows use an NPU pin backend (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`) implemented in DeepSpeed PR #9317 (https://github.com/deepspeedai/DeepSpeed/pull/9317). The native rate was measured on this Ascend 910B host with the Lingqu/UnifiedBus host fabric (confirmed with the device administrator); 100+ GB/s H2D is consistent with a mapped-host copy over Lingqu/UB, not a PCIe 5.0 x16 link (Zuo et al. Table 1 reports 151 GB/s per-die NPU-CPU read; Table 1 does not state its measurement configuration). Saved-activation offload at 12K moves 95.38 GB/step selected tensors for Qwen3-4B (5.814 s pinned step) and 88.97 GB/step for Qwen3.5-4B (7.133 s pinned step), implying average transfer rates of about 16.4 and 12.5 GB/s per direction; these averages include computation and are consistent with the measured copy bandwidths, but do not independently establish peak throughput. E2E ratios are smaller because only part of each step copies.

**Copy-path cross-check (2026-12-16).** Same-host 256 MiB, die 15, 4 KiB host pages, random data: Huawei ascend-dmi --bw 7.2.RC1 61.50/44.74 GB/s (stable over 64 MiB-1 GiB: H2D 61.2-61.7, D2H 44.74-44.78); default torch pin_memory() 60.79/44.18 GB/s; torch with PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True 116.87/44.20 GB/s; DeepSpeed native pin 117.49/44.60 GB/s (3 verified reps); PR #9317 retest 116.45/44.19 GB/s. In torch_npu CachingHostAllocator.cpp, pin_memory() calls ACL_HOST_REG_MAPPED only under pinned_mem_register=True; the DeepSpeed native pin path does aclrtMallocHost + npuHostRegister(ACL_HOST_REG_MAPPED). Enabling MAPPED registration raises H2D by about 92% while D2H changes by less than 0.1%, moving the H2D/D2H ratio from about 1.38x to about 2.64x. msprof on the DeepSpeed path shows one 256 MiB H2D MEMCPY_ASYNC task taking about 2.3 ms (116.7 GB/s) and four contiguous D2H tasks totaling about 6.1 ms (44.0 GB/s), consistent with wall-clock timing. D2H aggregate with 1/2/4 streams is 44.12/43.65/43.51 GB/s, suggesting a sustained copy-path limit of approximately 44 GB/s under the tested conditions. The underlying reason the tested ACL D2H path sustains about 44 GB/s remains open; we do not attribute the H2D/D2H difference to asymmetric fabric read/write bandwidth. The 117.5 GB/s H2D is below the 151 GB/s per-die NPU-CPU read bandwidth reported in Table 1, and the 4.2x/5.2x H2D speedups are pinned-vs-pageable measurements on this copy path, scoped to the tested MAPPED-registered path.

**NUMA node × device pinned-copy matrix (2026-12-14).** Devices 8-15 × nodes 0-7, 256 MiB, `h2d_d2h/bench.py --arm native-registered --sizes-mib 256 --warmup 5 --iters 30`, three reps per cell, one device at a time under `numactl --cpunodebind=N --preferred=N`; 192/192 runs succeeded. Every device had the same best node (node 2 for H2D, node 3 for D2H); max/min across nodes was 1.031-1.044 for H2D (3.1-4.4%) and 1.020-1.034 for D2H (2.0-3.4%). Device 15: node 0 vs node 7 = 117.14 vs 112.77 GB/s H2D and 44.64 vs 44.79 GB/s D2H. Even nodes are ~3% faster for H2D and odd nodes ~2% faster for D2H, uniformly across devices; this is not a per-device local-node preference. Two additional free devices (0,1) matched the same pattern. The 26% remote pinned-D2H penalty was measured on a 910B4 and did not reproduce on this 910B host. The matrix supports rank i -> node i as a memory-spreading convention with under 5% node effect; the physical die-to-node mapping remains unexposed. Devices 9/10 were busy at launch and were filled after they became free. Raw data: `data/exp_2026-12-14_numa8x8/summary_all.tsv`.

**H2D (GB/s)**

| Device | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | max/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 113.10 | 109.70 | 113.15 | 109.73 | 113.10 | 109.54 | 113.08 | 109.90 | 1.033 |
| 9 | 113.06 | 109.94 | 113.27 | 109.60 | 113.07 | 109.61 | 113.07 | 109.74 | 1.033 |
| 10 | 117.13 | 112.70 | 117.32 | 112.65 | 117.04 | 112.37 | 116.95 | 112.73 | 1.044 |
| 11 | 116.90 | 112.48 | 117.18 | 112.46 | 116.81 | 112.27 | 116.85 | 112.43 | 1.044 |
| 12 | 113.00 | 109.75 | 113.09 | 109.77 | 113.05 | 109.59 | 113.08 | 109.85 | 1.032 |
| 13 | 112.99 | 109.79 | 113.13 | 109.83 | 113.03 | 109.68 | 113.00 | 109.81 | 1.031 |
| 14 | 117.06 | 112.51 | 117.16 | 112.48 | 116.90 | 112.24 | 116.87 | 112.51 | 1.044 |
| 15 | 117.14 | 112.54 | 117.16 | 112.50 | 116.98 | 112.44 | 116.88 | 112.77 | 1.042 |

**D2H (GB/s)**

| Device | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | max/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 42.93 | 43.86 | 43.03 | 44.07 | 42.66 | 43.68 | 42.73 | 43.76 | 1.033 |
| 9 | 42.86 | 43.78 | 42.97 | 43.98 | 42.59 | 43.61 | 42.67 | 43.68 | 1.033 |
| 10 | 43.80 | 44.23 | 43.93 | 44.42 | 43.49 | 44.00 | 43.59 | 44.07 | 1.022 |
| 11 | 44.09 | 44.46 | 44.18 | 44.66 | 43.77 | 44.23 | 43.77 | 44.31 | 1.020 |
| 12 | 43.53 | 44.53 | 43.64 | 44.72 | 43.25 | 44.34 | 43.33 | 44.38 | 1.034 |
| 13 | 43.46 | 44.41 | 43.58 | 44.64 | 43.19 | 44.24 | 43.26 | 44.34 | 1.033 |
| 14 | 44.47 | 44.87 | 44.59 | 45.06 | 44.14 | 44.62 | 44.20 | 44.69 | 1.021 |
| 15 | 44.64 | 44.96 | 44.71 | 45.15 | 44.27 | 44.72 | 44.29 | 44.79 | 1.020 |

13. **How well do the frameworks spare Ascend users from numactl? (required, user 2026-12-01).** Rationale: the blog's framework section asks two questions of each training framework: (1) does it expose NUMA binding, so that users do not have to learn Linux tools such as `numactl` and the host's PCIe topology; and (2) does its binding reach performance parity with binding each rank by hand. The H200 answers both for a GPU that reports its NUMA node (DeepSpeed's launcher within 3% of `numactl` on every workload); the Ascend 910B NPUs report `numa_node=-1`, the harder case, and the blog's Methodology table currently lists explicit per-rank binding there. Report both results per framework: (1) exposure, what a user had to know or do beyond the framework's own option to get every rank onto its die's node (nothing; the device-to-node mapping plus a device order or core list; or `numactl` itself); (2) parity, pinned and pageable step time against per-rank `numactl` on the true mapping, within run-to-run noise or not. Expected from the code, to be confirmed: `deepspeed --bind_cores_to_rank` never queries the device; it splits the physical cores (or `--bind_core_list`, which must be ascending) evenly in local-rank order and adds strict `-m <node>` when a rank's cores fit one node (`deepspeed/utils/numa.py`), so with 8 ranks on the 8-node, 320-core Kunpeng it should bind rank N to node N, correct only if die N sits on node N. torchrun `--numa-binding=node` reads the device's PCI `numa_node` and maps -1 to node 0 (`torch/numa/binding.py`, `_get_numa_node_index_for_device_index`), so it should put every rank on node 0's cores, or fail if `torch_npu` does not expose the PCI address, and it binds cores only. Hugging Face Accelerate's CPU affinity option runs only when CUDA is available and asks NVML or AMD SMI for each GPU's node (`accelerate/utils/environment.py`), so on Ascend it does nothing. Megatron-LM leaves binding to the user. Steps, on 8 NPU dies in one job: (a) **Find the true device-to-node mapping** for every die used (dies 8-15 and the single-device die) from the PCIe topology, for example the `numa_node` of the root port above each NPU in `lspci -tv` / `/sys/bus/pci/devices/<root port>/numa_node`, or the vendor topology tool if it reports CPU affinity; record the method and the mapping. If no source gives a mapping, say so; that is itself the result. Result on our host (2026-12-08, extended 2026-12-14): `/sys/bus/pci/devices/<NPU BDF>/numa_node` and the `numa_node` of the root port above each NPU read -1 for all 16 d803 dies, `npu-smi -t board` has no NUMA field, and `npu-smi info -t topo` reports only the NPU-to-NPU HCCS/HCCS_SW matrix, with no CPU or NUMA column. The official `ascend-dmi --info --detail` does expose a `CPU Affinity` field, but it reports `0-39` for every one of the 16 NPU dies; the value is identical for all dies and does not change when the querying process is pinned to CPUs 40-79. It therefore does not give a per-die mapping: at most it says the whole set is affine to node 0. The published runs bind node 0 (single device), which matches that field, and rank i to node i (eight NPU dies) as a memory-spreading convention, not a verified per-die mapping. If 0-39 is the true affinity of every die, ranks 1-7 are remote; the convention trades that possible penalty (about 26% on pinned D2H in the earlier remote-node measurement) for spreading pinned host memory across nodes, and the eight-die rows were not rerun with all ranks on node 0. (b) **Launch matrix**, pageable and pinned (native), median of 3 each, so parity can be judged against run-to-run spread: unbound; per-rank `numactl --cpunodebind=<node> --preferred=<node>` on the mapping from (a); `deepspeed --bind_cores_to_rank` with no core list; if the mapping is not node = rank, `deepspeed --bind_cores_to_rank` with `ASCEND_RT_VISIBLE_DEVICES` ordered by node and a `--bind_core_list` covering those nodes, so each rank's chunk falls on its die's node; `torchrun --numa-binding=node` with `OMP_NUM_THREADS` set to cores per rank. Accelerate is not run (user, 2026-12-01: its row stays a code-reading claim). Workloads: optimizer offload (Qwen3-4B and Qwen3.5-4B, the PR #2 shapes) and saved-activation offload at 8K per die, where binding moved Ascend step time most. (c) **Verify** each rank's device, CPU list, memory policy, and `OMP_NUM_THREADS` from the `[affinity]` lines; flag any run whose node differs from the mapping. Report, per launch: whether every rank landed on its die's node; what the user had to supply beyond the framework option (nothing / mapping plus device order or core list / `numactl`); median step times and spread; and the ratio to the `numactl` launch, pinned and pageable. Blog use: the framework section reports, for the H200 and the Ascend, what each framework asks of the user to bind ranks correctly and whether the result matches binding by hand. If a DeepSpeed launch matches numactl within noise, the Ascend row of the Methodology table becomes DeepSpeed's launcher, noting what the user must supply; otherwise the framework gap bullet gets the measured gap. Also re-check that the PR #2 runs (node 0 single device, node = rank on eight NPU dies) matched the mapping from (a), and rerun any that did not.

**1b result (2026-12-09, dies 8-15; saved-activation pageable rerun 2026-12-15).** DeepSpeed's launcher matches per-rank numactl under the same rank→node convention, at the 4B launcher-matrix shapes: optimizer Qwen3-4B pageable 1.949 vs 1.949 s, pinned 1.891 vs 1.891; Qwen3.5-4B pageable 2.344 vs 2.345, pinned 2.288 vs 2.287; saved-activation Qwen3-4B pageable 3.677 vs 3.693 s (0.4%), pinned 2.808 vs 2.816; Qwen3.5-4B pageable 4.662 vs 4.632 s (0.6%), pinned 3.600 vs 3.618. Affinity: numactl and the DeepSpeed launcher both put rank N on cores 40N-40N+39 (OMP 40); unbound gets all 320 cores. Exposure: the DeepSpeed launcher must be given `--include=localhost:8,9,10,11,12,13,14,15`; with `--num_gpus=8` it ignores `ASCEND_RT_VISIBLE_DEVICES` and uses devices 0-7, which OOMs against the front devices. torchrun `--numa-binding=node` is unavailable on Ascend: `torch/numa/binding.py` calls the CUDA-only device-properties API and raises `Torch not compiled with CUDA enabled`. Median of 3 for every reported cell: optimizer 12/12 cells (36/36); saved-activation pinned 4 cells (12 runs); saved-activation pageable 4 cells rerun 2026-12-15 (12 runs); every launcher-vs-numactl cell is within about 0.6%. The saved-activation OMP 40 matrix is a diagnostic setting separate from the published OMP 1 saved-activation rows; the pageable cells match the published OMP 1 bound-pageable levels (3.661 s Qwen3-4B, 4.520 s Qwen3.5-4B). This comparison holds the convention fixed (both bind rank N to node N); it measures launcher overhead, not whether node N is the die's node.

**Official-setting check (2026-12-11 optimizer; saved-activation rerun 2026-12-15; dies 8-15, three runs).** Optimizer at the published 14B 8K / 9B 24K shapes, OMP 40, per-rank numactl vs DeepSpeed launcher: Qwen3-14B pageable 9017.8 vs 9016.2 ms (0.0177%), pinned 8899.8 vs 8910.0 (0.1146%); Qwen3.5-9B pageable 16103.6 vs 16103.4 (0.00124%), pinned 16024.5 vs 16025.0 (0.00312%). All four optimizer launcher comparisons are within 0.12%. Saved at 8K, OMP 1 (2026-12-15 rerun, three interleaved runs; per-rank numactl vs DeepSpeed launcher): Qwen3-4B pageable 3.702 vs 3.755 s (1.4%), pinned 2.895 vs 2.897 s (0.1%); Qwen3.5-4B pageable 4.661 vs 4.519 s (3.0%), pinned 3.677 vs 3.705 s (0.8%). All saved-activation launcher-vs-numactl cells are within about 3%, and the absolute times are within about 3% of the published table values (bound-pageable 3.661 s Qwen3-4B and 4.520 s Qwen3.5-4B). This is the check at the published rows; the earlier 4B launcher matrix is a separate check. The saved OMP 1 launcher arm used `omp1_launcher_wrap.py` to override `launch.py`'s default of 40 (see launcher and thread configuration below); the optimizer OMP 40 arm needs no override.

**Launcher and thread configuration (2026-12-14 check).** Published rows and launcher parity checks used DeepSpeed's launcher, with the thread setting recorded per launch:
- Single-device training rows (model-tensor, activation, saved-activation): DeepSpeed launcher `deepspeed --include localhost:15 --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank`. `launch.py` sets `OMP_NUM_THREADS` to the cores per rank, so these rows run with `OMP_NUM_THREADS=40`; the single-device activation logs record `[affinity] local_rank=0 cpus=0-39 mems=0-7 omp=40`. The pageable and pinned arms share this launch.
- Single-device copy rows (4 KiB H2D/D2H): the 2026-12-15 controlled random-buffer experiment uses DeepSpeed's launcher `--include localhost:15 --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank`.
- Multi-device published rows (2026-12-08): optimizer and activation use `bench_8gpu_npu.py --nproc 8`, and saved-activation uses `saved_activation_offload/bench_npu.py`, launched by DeepSpeed's launcher (`--include=localhost:8,9,10,11,12,13,14,15`; `--bind_cores_to_rank` on the bound/All arms and no bind flag on the unbound arms). Rank N gets cores 40N-40N+39 on bound arms. `OMP_NUM_THREADS` is 1 for untuned, pinned, and NUMA arms; 40 for optimizer `threads`/`All` and activation `All`; saved-activation uses 1 in all arms (its bound arms use `omp1_launcher_wrap.py` to reset the launcher's default 40 to 1). Optimizer/activation logs record `omp=1` or `omp=40` in `[affinity]`; the saved-activation bench's `[affinity]` line prints cpus/mems only and omits omp. Copy rows use DeepSpeed's launcher for single-device and eight-die runs.
- Launcher parity checks (separate from published multi-device rows): 1b compared DeepSpeed launcher with per-rank numactl at OMP 40 for both arms; the official-setting check used OMP 40 for optimizer and OMP 1 for saved-activation. For the saved OMP=1 launcher arm, `omp1_launcher_wrap.py` set `os.environ["OMP_NUM_THREADS"] = "1"` before `runpy.run_path` ran the bench, overriding `launch.py`'s 40 while keeping `--bind_cores_to_rank`. A 2026-12-14 CPU-only probe using `python3 -m deepspeed.launcher.runner --include=localhost:8,9,10,11,12,13,14,15 --bind_cores_to_rank --no_local_rank omp1_launcher_wrap.py thread_probe.py` recorded each rank r=0-7 with the wrapper as `OMP_NUM_THREADS=1 torch_num_threads=1 cpus=40r-40r+39 mems=0-7` (without wrapper: `OMP_NUM_THREADS=40 torch_num_threads=40` with the same cpus/mems; `torch_num_threads` is `torch.get_num_threads()`). The original saved logs did not print OMP, so this probe is the runtime thread record for the override. `torchrun --numa-binding=node` is the one launcher arm unavailable on this NPU stack: `torch/numa/binding.py` calls the CUDA-only `get_device_properties` API and raises `AssertionError: Torch not compiled with CUDA enabled` (`1b_torchrun_unavailable.log`).

**Do not** reuse DeepSpeed #8282 async-vs-blocking (pinned pool) as pin vs pageable. **Do not** reuse #8283 H200 GB/s as the only H2D/D2H figure if you can remeasure with the pageable arm.

**Optional:** GB200, model-tensor `--zero-stage 1`/`2` (optimizer-only; distinct from the activation checkpoint workload), model-tensor `--ablate-register`.

**Out of scope:** NVMe, DataLoader pin, blog prose.

---

## 2a. Host-memory measurement guidance for a new SKU (first write, huge pages, NUMA)

This section stands alone. Follow it on any accelerator (CUDA, XPU, Ascend NPU, C2C) before publishing a pin-vs-pageable number. It comes from the H200 study of 2026-10-23/24 (`job-20261023T131838Z`, `job-20261023T145721Z`, `job-20261023T221332Z`, `job-20261024T022512Z`; results in §6, “H200 host page size (transparent huge pages) and NUMA” and “H200 automatic NUMA balancing”). Use the H200 numbers only to compare against. Do not copy them onto another SKU's panel.

### Why this matters

1. **First write.** A host buffer that is allocated but never written is backed by the kernel's shared zero page. A pageable H2D copy from it reads that one page over and over and looks far faster than real data. On H200, 256 MiB pageable H2D measured 20.8 GB/s untouched vs 10.1 GB/s written, so the published pin speedup was 2.7x when the true value is 5.5x. D2H writes the host buffer, so it is not affected.
2. **Host page size.** Pageable copy cost can depend on whether host pages are 4 KiB or 2 MiB. On Ascend 910B, the older 256 MiB probe showed pageable H2D rising from 6.2 GB/s at 4K to a much higher 2M value, while the legacy mlock path stayed ~32.5; the 2 MiB pageable gain is real (the controlled check reproduces it with a written, verified buffer and ~1.0 THP coverage) but the native-pin buffer is a 4 KiB allocator, so it is recorded as a page-size sensitivity, not a pin speedup; in the earlier 4K-dense e2e sweep, 2 MiB pages shorten the pageable arm by 1.5-18% but do not close the model-tensor pin gap (pinning still leads by 1.14-1.21x). On H200 there is no bandwidth effect, because CUDA stages pageable copies through a driver buffer. In e2e training on H200, 2 MiB pages mostly removed slow outlier steps; those outliers turned out to be automatic NUMA balancing (item 4), which 2 MiB pages make ~500x cheaper. Separately, the activation checkpoint pageable arm keeps a ~1.3-1.5 s backward-phase gain at 2 MiB that is not fault-related (open, §6). Every SKU must be measured; the effect does not transfer between SKUs.
3. **NUMA placement.** A host buffer on a NUMA node remote from the device can cost a lot: 910B4 lost 26% on pinned D2H, H200 at most 6%; the 2026-12-14 910B matrix showed at most 3.4% across nodes. Record which node you used.
4. **Automatic NUMA balancing (`kernel.numa_balancing=1`).** On multi-socket hosts the kernel periodically unmaps the pages of long-lived host buffers to sample access, then migrates them. Each re-touch is a minor "hinting" fault. On H200 at 4K pages this was **all** of the steady-state minor faults: 1.6-6.8M per step, in both pinned and pageable arms, in backward and in the CPU Adam step, with 10-70 CPU-s of sys time per step. It makes step times noisy and can shift results by several percent. The DeepSpeed CPU Adam state (`exp_avg`/`exp_avg_sq`, `torch.zeros_like` on CPU) is pageable in **both** arms, so it is hit even when offload buffers are pinned. Opt out per process with `numactl --membind=all` (Rule 2).

### Required setup

- **Harness version.** `deepspeedai/DeepSpeedExamples`-layout clone at `VenusTZZ/DeepSpeedExamples`, branch `pin-memory-experiments-npu`, commit **`4b9c854` or later** (includes `48de051`, the Ascend scripts/records under `benchmarks/cpu_offload/results_blog/ascend_910b/`, and explicit `DS_PIN_MEMORY_BACKEND=native` / `DS_PIN_MEMORY_REGISTER_DEVICE=1` exports plus `COPYRESULT` backend/`ACL_HOST_REG_MAPPED` provenance in the Ascend wrappers). Check with `python benchmarks/cpu_offload/h2d_d2h/bench.py --help | grep -- --no-touch` and `grep -q DS_PIN_MEMORY_BACKEND=native benchmarks/cpu_offload/npu_bench/_blog_env_npu.sh`. If the flag or export is missing, the harness predates the controlled method or the explicit native-backend selection.
- **Record the host environment** alongside every result:
  ```bash
  cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
  touch /sys/kernel/mm/transparent_hugepage/enabled 2>&1   # read-only in most pods
  uname -r; ldd --version | head -1; ulimit -l; numactl -H | head -4
  cat /proc/sys/kernel/numa_balancing                       # 1 = automatic NUMA balancing on
  python -c "import torch; print(torch.__version__)"
  ```
  Also record the driver/runtime version, the device-to-NUMA mapping, and the host link (PCIe gen/width or C2C). For the NUMA mapping, read `cat /sys/bus/pci/devices/<device-BDF>/numa_node` on any accelerator; on CUDA, `nvidia-smi topo -m` also works.

### Rule 1 — write host buffers before timing (always)

- `h2d_d2h/bench.py` does this by default from `48de051`. Every result row has `"touched": true`.
- **Never publish a run made with `--no-touch`.** That flag only exists to reproduce the old artifact for comparison.
- In any custom script, `fill_()` (or otherwise write) every host buffer before the first timed copy.
- **Re-check old numbers.** Pageable H2D on this SKU measured with a bench older than `48de051` must be re-measured or confirmed to have used a written buffer. A pageable H2D that comes out higher than pageable D2H at large sizes is a warning sign; on H200 the artifact showed exactly that pattern.

### Rule 2 — bind to the device's NUMA node, and report it

- Microbench: run with `numactl --cpunodebind=<N> --membind=<N>`, where `<N>` is the device's node. Also run once unbound, so the number is comparable to unbound history.
- E2E: match how the published rows were run. If the published rows were unbound, run unbound and record the node the allocations landed on. Do not mix bound and unbound numbers in one chart.
- E2E: run under `numactl --cpunodebind=<dev node> --preferred=<dev node>`. The cuda `run.sh` scripts do this from DSE `31db0b7`; npu needs `NUMA_NODE=<n>`; `NUMA_BIND=0` opts out. Any explicit task policy (bind or preferred) also opts the process out of NUMA balancing. On H200, CPU threads or memory on the node remote from the GPU cost 1.1-3.3 s/step on activation checkpoint offload. `numactl --membind=all` disables balancing but leaves placement to the scheduler, which swung the same command between 7.38 and 8.82 s/step; use it only when the device node is unknown. Arm subprocesses inherit it; check that `/proc/<arm pid>/numa_maps` shows `bind:`. Report which mode you used. If you also want the balancing-on number, run both, back to back.

### Rule 3 — page-size conditions (if you measure huge pages)

Measure two conditions in a 2x2 design (page size x pin), back to back in the same job:

| condition | how to request it |
|---|---|
| `4k` (default) | nothing; confirm THP is `madvise` or `never`, so ordinary allocations land on 4K pages |
| `2m` | `THP_MEM_ALLOC_ENABLE=1 GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in the environment of every process, both driver and arms |

Each host allocation path has its own switch:

| allocation path | used by | made 2M by |
|---|---|---|
| PyTorch CPU tensors (`torch.empty`/`zeros`, c10 `alloc_cpu`) | pageable arms; ZeRO and offload host buffers | `THP_MEM_ALLOC_ENABLE=1` (check that your torch supports it: `grep -c THP_MEM_ALLOC_ENABLE $(python -c 'import torch,os;print(os.path.dirname(torch.__file__))')/lib/libc10.so` must be ≥1) |
| DeepSpeed native pin (DeepNVMe `posix_memalign`) | native pinned arms | `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` (glibc ≥ 2.35) |
| Accelerator-runtime pinned alloc (`cudaHostAlloc`, `torch.Tensor.pin_memory()`) | `torch` arm of `h2d_d2h` | nothing changes it; it is the control (expect 0%) |

- **Always set both variables for `2m`.** If only the PyTorch path gets 2M pages, the pageable arm also gains CPU-side speed (fewer TLB misses and page faults), and that gain would be misread as a transfer effect.
- If `/sys/kernel/mm/transparent_hugepage/enabled` is writable and you have root, `always` is an alternative. Record which method you used.
- Do not use hugetlbfs (`MAP_HUGETLB`, `HugePages_Total`) for this; the Ascend result and this method use THP.

The page-size sweep is a separate sensitivity experiment; the published e2e pin speedups use the default pageable allocation, not the forced-2M arm.

### Rule 4 — verify the page backing; a null result is meaningless otherwise

- **Microbench:** each `h2d_d2h` result row reports `host_thp_fraction_before`, `host_thp_fraction_after`, `thp_mem_alloc_enable`, and `glibc_tunables`. Accept the run only if the pageable and native arms show ≥0.90 at `2m` and ≈0 at `4k`. Sizes below 2 MiB cannot be fully THP-backed; report them, but do not gate on them.
- **E2E:** sample every arm process during the run. Read `Anonymous` and `AnonHugePages` from `/proc/<pid>/smaps_rollup`, and `minflt`/`majflt` from fields 10/12 of `/proc/<pid>/stat`, every 5 s. Accept `2m` only if `AnonHugePages / Anonymous` ≥ 0.90 for the arm processes.
- The H200 study's helper scripts do exactly this. They live in `autorun/hugepage/` of the `sfc_ds_pin_memory` workspace, not in the DSE repo; copy them or reimplement them:
  - `thp_probe.py`: per-allocation-path coverage gate.
  - `thp_sampler.py`: per-process coverage and fault sampler for e2e.
  - `overlap_probe.py`: copy concurrent with a GEMM. It calls the CUDA stream and event APIs directly; port it to `get_accelerator()` streams and events on non-CUDA devices.

### Rule 5 — e2e timing hygiene

- Use `--steps 10` or more (the activation and model-tensor benches default to 4, which is too noisy for a few-percent effect).
- Repeat each condition at least twice, interleaving `4k`/`2m`.
- **Report both average and minimum step time per arm.** On H200 the 2M effect was almost entirely in the gap between average and minimum, i.e. it removed slow outlier steps; reporting only the average overstated it.
- Report pin speedup within each page condition. Never compare pageable at 2M against pinned at 4K.
- To attribute a step-time difference, set `PIN_BENCH_STEP_PROBE=<dir>` (DSE `152e17c`). Per step and per phase (fwd/bwd/opt/sync) it logs wall time, minor faults, user/sys CPU, faults by thread name, and host `numa_hint_faults`/`numa_pages_migrated`. Summarize with `autorun/hugepage/analyze_steps.py`. If per-step faults ≈ `numa_hint_faults + numa_pages_migrated`, the noise is NUMA balancing; rerun bound.

### Commands (adapt model, sizes, and NUMA node to the SKU)

```bash
B=DeepSpeedExamples/benchmarks/cpu_offload
N=<device NUMA node>
# microbench, 3 reps, interleaved; add --skip-native-register on XPU
for rep in 1 2 3; do for c in 4k 2m; do
  E="THP_CONDITION=$c"; [ $c = 2m ] && E="$E THP_MEM_ALLOC_ENABLE=1 GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  env $E numactl --cpunodebind=$N --membind=$N python $B/h2d_d2h/bench.py --sizes-mib 4 64 256 1024
  env $E python $B/h2d_d2h/bench.py --sizes-mib 4 64 256 1024          # unbound
done; done
# e2e example (published SKU shape, e.g. Ascend Qwen3-4B), each condition twice, interleaved
env $E numactl --cpunodebind=$N --preferred=$N python $B/model_tensor_offload/bench.py --model Qwen/Qwen3-4B --batch 1 --seq 6144 --zero-stage 3 --steps 10
```

### What to report per SKU

| field | example |
|---|---|
| SKU, host CPU, link | Ascend 910B, Kunpeng-920 (320 CPUs, 8 NUMA nodes), Lingqu/UnifiedBus host fabric |
| THP mode, `/sys` writable, kernel, glibc, torch, runtime | `madvise`, no, 6.x, 2.39, 2.14.0, CANN x.y |
| harness commit, `touched` | `48de051`, true |
| NUMA node used, bound/unbound | node 0, bound |
| `numa_balancing`, e2e launch policy | 1, `--cpunodebind=0 --preferred=0` |
| per arm x size x condition: H2D/D2H GB/s (median and min-max of reps), `host_thp_fraction` | pageable 256 MiB 4k: 6.4 / …, 0.0 |
| e2e per arm x condition: avg and min step, pin speedup, THP coverage, minflt | … |

### How to read the result

- **2M pageable bandwidth within ~10% of 4K pageable:** page size does not matter for this SKU's DMA path (the H200 outcome).
- **2M pageable reaches ≥70% of pinned:** the SKU's pageable path is page-count bound (the Ascend outcome). Run e2e before claiming anything; the microbench alone does not show a training benefit.
- **Pinned arms move between 4K and 2M:** the effect is CPU-side, not transfer. Say so; do not credit it to DMA.
- **Huge pages are never presented as a replacement for pinning** unless e2e pin speedup at 2M is within noise of 1.0x on that SKU.

---

## 2b. Ascend 910B and Arc Pro B60: collecting the single- and multi-device matrix (2026-11-13)

**Goal:** an Ascend 910B row and an Arc Pro B60 row for every H200 cell below, so the blog's single-device and multi-device tables get both columns. Match the H200 method exactly. Where a SKU cannot run a cell, return the command, the DeepSpeed and DeepSpeedExamples commits, and the error instead of skipping it. Return tables and job IDs to the blog owner; do not edit the README.

### H200 reference set (what to match)

| Devices | Workload | H200 shape | Arms | H200 jobs |
|---------|----------|------------|------|-----------|
| 1 | Model-tensor offload | ZeRO-3 parameter + optimizer CPU offload, Qwen3-8B / Qwen3.5-9B, 4096 tokens | pinned (native) vs pageable; bound and unbound | `20261107T043012Z` |
| 1 | Activation checkpoint offload | `activation_offload/bench_8gpu.py --nproc 1 --zero2_offload --modes ds_async`, packed 4096-token samples, 256K tokens | pinned vs pageable (activation pool + optimizer buffers together); bound and unbound | `20261111T160827Z`, `20261111T171212Z`; capacity `20261111T144343Z` |
| 1 | Saved-activation offload | `--offload-optimizer --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2`, 64K tokens | pinned vs pageable; bound and unbound | `20261107T202125Z` |
| 1 | Host-device copies | `h2d_d2h/bench.py`, 256 MiB, written buffers | pageable, torch, native-unregistered, native-registered | `20261024T171244Z`, `20261023T131838Z` |
| N | Optimizer offload | ZeRO-2 + CPU Adam, 4096 tokens per device, the family's two largest models (H200: Qwen3-32B, Qwen3.5-27B) | pinned vs pageable × launch: torchrun `OMP_NUM_THREADS=1`; torchrun `OMP_NUM_THREADS=<cores per rank>`; per-rank `numactl` with 1 thread (binding alone); per-rank `numactl` with cores-per-rank threads; torchrun `--numa-binding=node` with 1 and cores-per-rank threads; `deepspeed --bind_cores_to_rank`; plus a ZeRO-2 GPU-AdamW control | `20261111T024327Z`; binding alone `20261113T112753Z`; torchrun binding `20261113T151443Z` |
| N | Activation checkpoint offload | ZeRO-2 GPU AdamW, packed 4096-token samples, `ds_async`; capacity walls, then pin × placement at one length inside the window | placements: unbound, per-rank `numactl`, torchrun `--numa-binding=node`, `deepspeed --bind_cores_to_rank` | walls `20261110T002045Z`, `20261110T011111Z`; placement `20261112T192249Z` |
| N | Saved-activation offload | `saved_activation_offload/bench.py --zero2-gpu` under torchrun; capacity walls (vs `--mode none`), then pin × placement inside the window | same four placements | walls `20261110T200243Z`, `20261110T213152Z`; placement `20261110T223544Z` |
| N | Host-device copies | one `h2d_d2h/bench.py` rank per device under a launcher, all copying at once, plus a one-device baseline in the same job (needs the `LOCAL_RANK` fix, §2 item 9) | pageable vs native-registered × launch: torchrun unbound, torchrun `--numa-binding=node`, `deepspeed --bind_cores_to_rank` | `20261113T151443Z` (per-rank `numactl` reference: `20261113T091012Z`) |

### Choosing shapes on smaller devices (do not copy H200 lengths)

- **Size with fp32 optimizer state:** fp32 master weights plus Adam moments are 12 bytes per parameter. ZeRO-2 and ZeRO-3 shard them across ranks.
- **Activation workloads, single and multi-device:** use a length where offload is needed. Plain checkpointing (or, for saved-activation offload, training without checkpointing) must run out of device memory, or fit within about 5% of usable HBM, while the offload arm fits. Find the wall first with a short ladder at one timed step per cell, and report the last passing and first failing lengths with the failure type.
- **Optimizer offload, multi-device:** use the largest models in the family for which ZeRO-2 with GPU AdamW runs out of memory, or sits within about 10% of usable HBM, and run that GPU-AdamW control cell. If GPU AdamW fits with room to spare, offload is not justified for that model; say so.
- **Host RAM:** the offloaded volume times the number of ranks must fit with margin. On H200, saved-activation offload held about 7.3 MB (Qwen3-8B) and 9.1 MB (Qwen3.5-9B) of host buffers per token per rank, and its capacity was host-bound.
- **One length per workload for the pin × placement matrix,** inside the capacity window for every model on that SKU.

### Harness status per SKU (read before running)

- **Accelerator-agnostic:** `saved_activation_offload/bench.py` and `h2d_d2h/bench.py` use DeepSpeed's accelerator abstraction. Saved-activation offload runs under torchrun with `--zero2-gpu` (DSE `53096d8`). Ranks refuse to run discovery, so prepare manifests once with `--prepare-seqs` and `--discover-calib-seqs`.
- **CUDA-only today:** `activation_offload/bench_8gpu.py`, used for the multi-device activation checkpoint and optimizer offload cells and for the single-device 256K rows. It calls the CUDA memory-statistics APIs directly (22 call sites), and its `--numa_bind node` uses `nvidia-smi`. Port those to `get_accelerator()` before Ascend or B60 runs, or report a named limitation.
- **Per-rank binding:** `benchmarks/cpu_offload/numa_bind_rank.sh` and `bench_8gpu.py --numa_bind node` map each rank to its device's NUMA node through `nvidia-smi` and `CUDA_VISIBLE_DEVICES`. On Ascend, use the NPU's PCI `numa_node` with `ASCEND_RT_VISIBLE_DEVICES`. On B60, use the GPU's PCI `numa_node` with `ZE_AFFINITY_MASK`. Confirm the result with `numactl --show` inside a rank.
- **`torchrun --numa-binding`:** we used it on CUDA only. Check that it works on your device; if it does not, report the cell as not available.
- **`deepspeed --bind_cores_to_rank`:** device-agnostic, but it splits cores by local rank order, not by device. Check that device numbering follows NUMA order on your host, and report the mapping.
- **Pinned arm:** Ascend uses native-registered pinning (`aclrtHostRegisterV2`; parity with Torch's pinning is unmeasured). B60 uses Torch's XPU pinning (`--skip-native-register`), because native has no XPU registration hook and would copy at pageable speed.

### Per-cell rules (same as H200)

- **Steps:** end-to-end cells use 10 timed steps after 1 warmup, with 2 repeats. Microbenchmarks report the median of 3. When several devices copy at once, size the iterations so each timed window lasts tens of seconds (H200: 4000 iterations pinned and 800 pageable at 256 MiB), or start-up jitter will keep the windows from overlapping.
- **Verdict:** take it from the result record's `ok` field and a finite loss, never from the exit code. Exclude runs with NaN or Inf loss (see the NaN filter). Use seeded weights (DSE `aa84be8` or later).
- **Placement:** published cells, single and multi-device, bind each machine the way its users would have to (user, 2026-12-01, replacing the 2026-11-13 launcher-only rule). Where the accelerator reports its NUMA node (H200), use the launcher's own binding: `deepspeed --bind_cores_to_rank`, with torchrun `--numa-binding=node` for the framework comparison. On Ascend, DeepSpeed's launcher `--bind_cores_to_rank` binds each rank to its cores and memory node; because the NPUs report `numa_node=-1` and no per-die mapping is exposed (`ascend-dmi --info --detail` reports CPU Affinity 0-39 for every die; item 13), the eight-die rows use rank i → node i as a memory-spreading convention and the single device binds node 0 (`--bind_core_list=0-39`), with the device-to-node mapping recorded. On this 910B host the 2026-12-14 pinned-copy matrix found no per-device node preference (at most 4.4% H2D and 3.4% D2H across nodes). Never assume node = rank or node 0 for an unverified machine. The blog's Methodology table lists the binding per machine. With one device, give DeepSpeed's launcher `--bind_core_list` for the device's node; verify every rank's placement from the bench's `[affinity]` (CPUs, memory nodes, `OMP_NUM_THREADS`) and `[numa]` lines, counting distinct `local_rank` values, since concurrent prints can interleave. Verify every rank's placement from the bench's `[affinity]` (CPUs, memory nodes, `OMP_NUM_THREADS`) and `[numa]` lines, counting distinct `local_rank` values, since concurrent prints can interleave.
- **Record per SKU:** `kernel.numa_balancing`, `ulimit -l`, the DeepSpeed commit (and whether it is code-equivalent to upstream), the DeepSpeedExamples commit, the host CPU, the device-to-node map, and which devices share a PCIe switch or uplink (on H200, GPU pairs share one, which halves pinned bandwidth per GPU when all eight copy).

### What to return

For every cell: SKU, device count, model, shape, placement, threads, arm, per-repeat step times for both arms, peak device memory, host footprint, losses, job ID, and commits. For capacity walls: last passing and first failing length, with the failure type (device OOM or host kill). Use the same table shapes as the H200 rows in the blog.

## 3. Suggested agent sequence

1. Push nested-clone harness (HF `--model`, activation checkpoint workload flags, offload size) to `sfc-gh-truwase` and open a new PR against `deepspeedai/DeepSpeedExamples` — #1015 is already merged, not a target to push onto.
2. Collect B60: model-tensor + H2D/D2H (`--skip-native-register`; no `--ablate-register`) + the activation checkpoint workload + saved-activation (smaller IDs from §2; saved-activation batch 1 × seq 2048). Log DeepSpeed commit ≥ #8283, transformers, SKU, `ulimit -l`, Torch version. Named limitation if activation engine or Qwen3.5 fails.
3a. Ascend 910B rows are already measured; the 910B4 rows in section 6 are historical. GH200 H2D/D2H, activation checkpoint, and saved-activation are in `ds-pin-Xinyu-experiment.pdf`. GH200 model-tensor is optional.
4. Drop `DRIVERRESULT=` JSON (and H2D/D2H CSV) in a results dir **outside** the blog README unless the blog owner asks to copy figures.
5. Hand numbers back. Do not start `blogs/pinned-offload/08-2026/README.md`.

---

## 4. DeepSpeed leftovers (only if they block a harness)

Routing for ZeRO/FPDT/writer is on `master`. Not a mega-PR. Ignore `tjruwase/pin-memory-route-bypass` WIP.

Only touch DeepSpeed if a bench cannot run (e.g. activation engine missing on XPU — document, do not silently skip Intel model-tensor).

Stale RTD (`docs/code-docs/source/memory.rst` still describing native as mlock-only) is a **docs** fix for a later DeepSpeed PR, not this DSE PR.

---

## 5. Rules

- Commits: `--signoff`. Push DSE to **`sfc-gh-truwase`**. **No PRs or pushes to `deepspeedai/*` until the blog is completed** (owner instruction, 2026-10-23).
- Host-memory measurements follow §2a: written buffers, NUMA recorded, THP backing verified.
- Do not update `git config`.
- Do not commit the nested clone into the DeepSpeed repo (`/DeepSpeedExamples/` is gitignored).

---

## 6. Blog results checklist (2026-09-26)

**H200 box:** 8×H200 node `tunji-h200-n1g8-ds-pin-0`, **one GPU** (`WORLD_SIZE=1`). Torch `2.14.0+cu130`, transformers `5.16.0.dev0`, flash-attn `2.8.3`, `ulimit -l unlimited`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, DeepSpeed on `PYTHONPATH`. Logs: `autorun/logs/job-<id>.log`. Liger `0.8.3` applied only to the activation checkpoint workload on Qwen3-8B (not model-tensor, H2D/D2H, or Qwen3.5-9B text) -- **superseded 2026-10-16**: the torch214 env's liger-kernel `0.8.4` now also attaches to the activation checkpoint workload on Qwen3.5-9B text (`job-20261016T162911Z`); model-tensor and H2D/D2H remain unaffected.

**Publish bar:** Arc Pro B60 + H200 + **Ascend 910B** (GH200 optional as of 2026-10-20) for model-tensor and activation checkpoint on **Qwen3**; saved-activation blocks on H200 Qwen3-8B (GH200 optional), on B60, and on Ascend 910B (12K collected; 910B4 historical 1.14×). **Qwen3.5 is a publish gate, own chart** (H200 Qwen3.5-9B rows all collected). GeForce was dropped from the blog (2026-10-20). **Not met** — H200 Qwen3 rows, Ascend 910B rows, and GH200 H2D/D2H, activation checkpoint, and saved-activation rows are collected. B60 model-tensor is missing (GH200 model-tensor is optional). **Note (2026-10-11):** the H200 saved-activation row below was collected under the old narrow (MLP-only) `--offload-modules` scope and the old `--offload-tensors` 1/2/3 cap; the scope was since widened to the whole decoder layer (see `SAVED_ACTIVATION_OFFLOAD_PLAN.md` §6) and K-capping was found to be a negative result. The widened-scope `--credits`=1 data (`job-20261011T171729Z`) is now the dataset of record for this row; **confirmed 2026-10-20** as the published H200 figure, and `BLOG_PLAN.md` now specifies these settings (`N=1`, `M=2`, `--offload-tensors -1`), so this row is met.

### H200 workloads to be published (summary table)

| Workload | Description | Model & seqlen | Pinned speedup |
|---|---|---|---|
| **(1) Param-optimizer offload** | ZeRO-3 parameter + optimizer CPU offload (`model_tensor_offload/bench.py`) | Qwen3-8B, batch 1 x seq 4096 | **3.40x** (13.583->3.998s, 302->1025 tok/s)^1 |
| **(2) Activation checkpoint workload** | ZeRO-2 CPU AdamW optimizer offload + activation checkpointing - Liger fused-linear-CE + TiledMLP + fused CE | Qwen3-8B, batch 1 x seq 64K (65536) | **1.19x** (29.990->25.303s, 44.66 GB) |
| **(3) Saved-activation offload** | Credit-bounded saved-tensor-hook offload, no rematerialization, widened whole-decoder-layer scope, `--credits 1`, ZeRO-2 CPU AdamW | Qwen3-8B, batch 1 x seq 64K (65536) | **3.80x** (125.345->33.002s) |
| **(4) H2D/D2H** | Host<->device transfer microbenchmark, native-registered pin vs. pageable (256 MiB transfers) | n/a (no model) | H2D **5.47x** (10.13->55.40 GB/s), D2H **3.35x** (16.38->54.93 GB/s)^2 |

^2 Remeasured 2026-10-23 (`job-20261023T131838Z`, median of 3 reps, unbound like the original). The earlier 2.67x (20.76 GB/s pageable H2D, `job-20260925T211614Z`) was a measurement artifact: the bench never wrote the pageable buffer, so H2D read the kernel's shared zero page. Re-running the old untouched behavior reproduces it (20.39-20.86 GB/s); with the buffer written, pageable H2D is 10.13 GB/s. D2H writes the host buffer, so it was not affected (15.35 then, 16.38 now).

^1 The published 3.40x is a historical snapshot (`job-20260928T140704Z`); 2026-10-12 re-runs on the same node/config land ~2.8-2.96x due to day-to-day node drift, not a regression - see the regression-check section below.

### Ascend 910B4 workloads collected (historical summary table)

| Workload | Description | Model & seqlens | Pinned speedup |
|---|---|---|---|
| Model-tensor | ZeRO-3 CPU param+optim offload | Qwen3-4B (4.0B), bs1 x seq1024 | **1.85x** (21.26->11.48 s, 48->89 tok/s) |
| Model-tensor | ZeRO-3 CPU param+optim offload | Qwen3-4B (4.0B), bs1 x seq2048 | **1.47x** (19.32->13.16 s, 106->156 tok/s) |
| Model-tensor | ZeRO-3 CPU param+optim offload | Qwen3.5-4B (4.2B), bs1 x seq512 | **1.32x** (14.45->10.95 s, 35->47 tok/s) |
| Model-tensor | ZeRO-3 CPU param+optim offload | Qwen3.5-4B (4.2B), bs1 x seq1024 | **1.29x** (17.95->13.95 s, 57->73 tok/s) |
| Activation checkpoint | ZeRO-2 CPU AdamW optimizer offload + activation checkpointing - Liger fused-linear-CE + TiledMLP + fused CE (recipe C) | Qwen3-4B (4.0B), bs1 x seq8192 | **1.23x** (15.44->12.60 s) |
| Activation checkpoint | ZeRO-2 CPU AdamW optimizer offload + activation checkpointing - Liger fused-linear-CE + TiledMLP + fused CE (recipe C) | Qwen3.5-4B (4.2B), bs1 x seq8192 | **1.08x** (92.58->85.85 s) |
| Saved-activation offload | Credit-bounded saved-tensor-hook offload, no rematerialization, widened whole-decoder-layer scope, `--credits 1`, ZeRO-2 CPU AdamW | Qwen3-4B, batch 1 x seq 2048 | **1.14x** (9.48->8.34 s) |
| H2D (host -> device) | native-registered vs pageable | 256 MiB | **4.01x** (6.48->25.97 GB/s) |
| D2H (device -> host) | native-registered vs pageable | 256 MiB | **3.95x** (6.71->26.49 GB/s) |

Environment: single Ascend 910B4, **29.5 GiB HBM** (32 GiB physical, ~2.5 GiB firmware-reserved); Kunpeng-920 host (PCIe Gen4 x16), 42-core container CPU quota.

**Rerun required (2026-11-05):** the blog publishes **bound** Ascend numbers. Re-run every row above (Qwen3 and Qwen3.5) under `numactl --cpunodebind=<NPU node> --preferred=<NPU node>` (npu `run.sh` with `NUMA_NODE=<n>`), and record `kernel.numa_balancing`, `ulimit -l`, and the node. Re-run H2D/D2H with host buffers written before timing (current `h2d_d2h/bench.py` default; never `--no-touch`); the 6.48 GB/s pageable H2D above is not confirmed to be a written buffer. If the 4K-vs-2M pageable H2D result (~6.4 vs ~23 GB/s) is to be cited, re-measure it the same way (§2a Rules 1–4).

### Ascend 910B workloads collected (summary table, current blog data)

Single 64 GB die of an 8-NPU-board (16-die) Ascend 910B host, bound to the accelerator's NUMA node (DeepSpeed's launcher `--bind_cores_to_rank --bind_core_list=0-39` for model-tensor, activation, saved-activation, and the single-device copy; the NPU PCI devices and their root ports report `numa_node=-1`, and the official diagnostic reports CPU Affinity 0-39 for every NPU die, so both bind node 0's cores and memory). Node 0 is a fixed reference for the single device, not a verified die affinity; the eight-die runs spread rank i to node i to distribute pinned host memory, so the same NPU die 15 (NPU 7 Chip 1) is rank 7 and binds node 7 there. An 8-device × 8-node pinned-copy matrix on this host found no device-specific node preference (max/min 3.1-4.4% H2D, 2.0-3.4% D2H; device 15 node 0 vs node 7: 117.14/112.77 GB/s H2D and 44.64/44.79 GB/s D2H); the earlier 26% remote penalty was a 910B4 measurement and did not reproduce here. Models from configs with random weights, bf16, batch 1, 10 timed steps, 1 warmup. Single-device pinned arms use the native backend (`ACL_HOST_REG_MAPPED`); the activation row also uses native pin. Multi-device values are the current blog table (2026-12-08).

**Single device (blog table "Single device: pinning speedup")**

| Workload | Model & shape | Pinned speedup | Notes |
|---|---|---|---|
| Model-tensor | Qwen3-4B, seq 6144 | **1.31x** | 3.860 -> 2.938 s, 47.08 GB peak, native pin; no-offload 6K OOM |
| Model-tensor | Qwen3.5-4B, seq 4096 | **1.30x** | 3.943 -> 3.039 s, 41.56 GB peak, native pin; no-offload 4K OOM |
| Activation checkpoint | Qwen3-4B, 128K packed 4K, `ds_async` | **1.02x** | 36.525 -> 35.770 s, 56.63 GB reserved peak, native pin; no-offload 128K OOM |
| Activation checkpoint | Qwen3.5-4B, 72K dense, `hf_offload` | **1.01x** | 38.481 -> 38.021 s, 60.10 GB reserved peak, native pin; no-offload 72K OOM |
| Saved-activation | Qwen3-4B, 12K | **1.21x** | 7.034 -> 5.814 s, 40.90 GB reserved peak, native pin; no-offload OOM above the 8K wall (7K passes) |
| Saved-activation | Qwen3.5-4B, 12K | **1.19x** | 8.514 -> 7.133 s, 61.32 GB reserved peak, native pin; no-offload OOM above the 6K wall (5K passes) |
| H2D/D2H, one device, 4K | 256 MiB | **4.2x / 1.6x** | pageable 28.31/27.97 -> native 117.49/44.60 GB/s (4 KiB both arms, random buffers, controlled method, 2026-12-15) |
| H2D/D2H, one device, 2M | 256 MiB | pageable only | pageable 59.69/43.16, native 117.53/44.60 (random buffers, controlled method, 2026-12-15, 3 reps); 2M pageable is real but not a same-page pin speedup |
| H2D/D2H, eight devices, 4K | 256 MiB | **5.2x / 3.5x** | pageable 11.39/11.30 -> native 59.50/39.39 GB/s per die (random buffers, controlled method, synchronized ranks, 2026-12-15) |
| H2D/D2H, eight devices, 2M | 256 MiB | pageable only | pageable 39.77/37.27, native 59.72/39.39 per die (random buffers, controlled method, 2026-12-15, 3 reps); 2M pageable is real but not a same-page pin speedup |

Every training row needs offload. Model-tensor without offload runs out of memory at 6K (Qwen3-4B: a fragmentation failure, tried 14.99 GiB with 23.51 GiB free after 37.46 GiB was already allocated; the 7K control OOMs cleanly with 8.52 GiB free) and at 4K (Qwen3.5-4B: tried 15.67 GiB with 6.12 GiB free); activation checkpoint runs out at 128K (tried 37.10 GiB with 10.26 GiB free) and at 72K (tried 34.10 GiB with 33.20 GiB free). Saved-activation at 12K is above the measured no-offload wall: Qwen3-4B passes at 7K (59.61 GB allocated) and OOMs at 8K; Qwen3.5-4B passes at 5K (60.01 GB) and OOMs at 6K, so 12K cannot fit. The 7.3 MB per token per rank arithmetic agrees (about 87 GB at 12K). The model-tensor and activation rows are direct OOM runs; the saved-activation rows are bounded by measured walls.

**Multi-device (8 NPU dies, Phy-ID 8-15 = both dies of NPU 4-7; blog table "Multiple devices: pinning, NUMA placement, and CPU threads")**

| Workload | Qwen3 (Pinning / NUMA / CPU threads / All) | Qwen3.5 (Pinning / NUMA / CPU threads / All) |
|---|---:|---:|
| Optimizer offload, Qwen3-14B 8K / Qwen3.5-9B 24K tokens per NPU | 1.11 / 1.02 / 1.58 / 1.81 | 1.05 / 1.02 / 1.22 / 1.28 |
| Activation checkpoint offload, Qwen3-4B 76K / Qwen3.5-4B 64K tokens per NPU | 1.02 / 1.01 / - / 1.02 | 1.01 / 1.00 / - / 1.01 |
| Saved-activation offload, Qwen3-4B / Qwen3.5-4B 8K tokens per NPU | 1.16 / 1.21 / - / 1.58 | 1.34 / 1.25 / - / 1.57 |

The multi-device Pinning column is **untuned / pinned-unbound**, matching the H200 tables; the bound pageable -> bound pinned ratio is in the hidden source note. NUMA and All are against the untuned unbound launch. All saved-activation values are medians of three per-run ratios. Optimizer/activation/saved: 8 NPU dies, 10 steps, 1 warmup (5 for saved), 2026-12-08.

**Current method and provenance.** Single-device rows bind node 0's cores and memory with DeepSpeed's launcher `--include localhost:15 --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank` (which sets `OMP_NUM_THREADS=40`) for model-tensor, activation, saved-activation, and the single-device copy, and use native pin. All single-device training rows were collected 2026-12-07 on device 15, 3 reps; the single-device copy rows use the 2026-12-15 controlled random-buffer experiment. Multi-device rows use NPU dies 8-15 (both dies of NPU 4-7) on 2026-12-08, 3 reps, with `bench_8gpu_npu.py` (optimizer/activation) and `saved_activation_offload/bench_npu.py` under DeepSpeed's launcher (`--include=localhost:8,9,10,11,12,13,14,15`): unbound arms omit binding, bound/All arms use `--bind_cores_to_rank`, and OMP_NUM_THREADS is 1 except 40 for optimizer `threads`/`All` and activation `All` (saved-activation uses 1 in all arms); see launcher and thread configuration above. Copy rows use pageable vs the native path, median of 3.

**Capacity walls (current shapes).** Activation (single device): Qwen3-4B 128K packed 4K peaks 56.63 GB reserved (49.15 GB allocated); Qwen3.5-4B 72K dense peaks 60.10 GB reserved (51.33 GB allocated). Saved-activation (single device): Qwen3-4B 12K peaks 40.90 GB reserved (25.99 GB allocated); Qwen3.5-4B 12K peaks 61.32 GB reserved (38.18 GB allocated). Older 4K-dense capacity walls (Qwen3-4B: plain checkpointing 15.76/21.26/31.92/53.55 GB at 8K/32K/64K/128K, OOM at 256K; offload OOM at 128K) are historical and not the current rows.

**Pinned-arm backends.** Model-tensor, activation, and saved-activation all use the bench's native arm, which uses the Ascend NPU pin backend (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`); implementation is in DeepSpeed PR #9317 (https://github.com/deepspeedai/DeepSpeed/pull/9317). The activation row no longer uses PyTorch's pinning backend. The copy table's native arm uses the same NPU pin backend.

**Kernels.** `flash-linear-attention 0.6.0` and `liger-kernel 0.8.4` are installed and run on NPU through `triton-ascend`; `causal-conv1d` and `flash-attn` are CUDA-only and not installed, so Qwen3.5's causal conv1d uses the PyTorch `F.conv1d` fallback. Qwen3.5 activation/saved rows are published; the old "fla missing" blocker is obsolete.

**Status.** All single- and multi-device 910B rows above are collected; B60 remains missing. Environment: CANN 9.1.0, driver 26.1.1, torch 2.10.0+cpu, torch_npu 2.10.0.post7, transformers 5.19.0, DeepSpeed 0.19.9+68faa67c plus the Ascend NPU pin backend (implementation in DeepSpeed PR #9317, https://github.com/deepspeedai/DeepSpeed/pull/9317; see Copy-path provenance), DeepSpeedExamples 4b9c854 (Ascend scripts and compact copy JSON records at `benchmarks/cpu_offload/results_blog/ascend_910b/`); `kernel.numa_balancing=1`, `ulimit -l unlimited`.

**Resolved (2026-10-21):** saved-activation offload is accelerator-agnostic in DeepSpeedExamples (DeepSpeed accelerator abstraction), so it runs on CUDA, XPU, and Ascend NPU. Ascend 910B4 (1.14×, Qwen3-4B batch 1 × seq 2048) was a required, collected row (historical; current rows are Ascend 910B), and B60 saved-activation is now required. `BLOG_PLAN.md` is updated; `LAYOUT.md` may still carry the old CUDA-only language.

### H200 headline results (quick reference)

| Workload | Key config | Result |
|---|---|---|
| **Model-tensor offload** (Qwen3-8B) | ZeRO-3 param+optim CPU offload, batch 1 x seq 4096 | **3.40x** (13.583->3.998 s), 302->1025 tok/s (2026-10-12 re-runs land ~2.8-2.96x — see note below) |
| **Activation checkpoint workload** (Qwen3-8B) | ZeRO-2 CPU AdamW (`--offload-optimizer`, optimizer-only, params on GPU), Liger + TiledMLP + fused linear CE, batch 1, seq 64K | **1.19x** (29.990->25.303 s), 44.66 GB |
| **H2D/D2H microbench** | 256 MiB transfers, native-registered pin vs pageable | H2D **5.47x** (10.13->55.40 GB/s), D2H **3.35x** (16.38->54.93 GB/s) (`job-20261023T131838Z`, host buffer written before timing; supersedes the 2.67x zero-page artifact) |
| **Saved-activation offload** (Qwen3-8B) | Widened scope, `--offload-tensors -1`, `--credits 1`, ZeRO-2 CPU AdamW, batch 1, seq 64K | **3.80x** (125.345->33.002 s) |

**Footnote (2026-10-24):** the speedups above are unbound, balancing-on runs. Bound re-runs (see the "H200 bound re-run of the published rows" table below) give MT 2.82x, ACT 1.15x, SAO 2.83x. Quote bound numbers with the placement stated.

Full evidence, job IDs, and per-seqlen breakdowns for each row are in the tables below.

### H200 4K vs 2M page size, all workloads, bound (2026-10-27, `job-20261027T132751Z`)

Every run bound to GPU0's node (`numactl --cpunodebind=0 --preferred=0`, the `run.sh` launch). Page size is the only variable. 2M arms: 95-99.7% of host memory on 2 MiB pages; 4K arms: 0%. All memory on node 0. Script: `autorun/hugepage/bound_sweep_4k_2m_job.sh`, chained after the probe via `env_probe_sweep_job.sh`. Medians; seq rows are one run per arm per page size.

| Workload | 4K pageable -> pinned (speedup) | 2M pageable -> pinned (speedup) |
|---|---|---|
| Model-tensor, seq 4096 | 10.46 -> 3.82 s (2.74x) | 10.37 -> 3.68 s (2.82x) |
| Activation checkpoint, seq 8192 | 7.03 -> 4.30 s (1.63x; 1.68x by min step) | 7.10 -> 4.15 s (1.71x) |
| Activation checkpoint, seq 65536 | 30.48 -> 26.64 s (1.14x) | 30.46 -> 26.59 s (1.15x) |
| Saved-activation, seq 8192 | 16.04 -> 5.33 s (3.01x) | 15.82 -> 5.23 s (3.03x) |
| Saved-activation, seq 16384 | 26.46 -> 8.00 s (3.31x) | 26.06 -> 7.88 s (3.31x) |
| Saved-activation, seq 32768 | 47.97 -> 14.57 s (3.29x) | 47.13 -> 14.43 s (3.27x) |
| Saved-activation, seq 65536 | 92.01 -> 32.39 s (2.84x) | 90.15 -> 32.22 s (2.80x) |
| H2D 256 MiB (median of 3) | 10.20 -> 55.40 GB/s (5.43x) | 10.56 -> 55.54 GB/s (5.26x) |
| D2H 256 MiB (median of 3) | 17.06 -> 54.97 GB/s (3.22x) | 17.92 -> 55.32 GB/s (3.09x) |
| H2D 1 GiB (median of 3) | 9.44 -> 55.43 GB/s (5.87x) | 9.75 -> 55.57 GB/s (5.70x) |

**Reading:** with placement fixed, page size moves any H200 arm by 4% or less, and pin speedups by 0.08x or less. Pinned gains slightly more than pageable from 2M. Huge pages don't close the pin gap. The earlier 2M step-time gains were NUMA placement and balancing, not page size.

**Staging probe (same job):** pageable copies make no `mlock` calls and no extra `ioctl`/`mmap` calls compared with pinned copies (40 copies of 256 MiB, 4K and 2M). That's no per-copy pinning syscall on CUDA. Kernel-internal page pinning (`pin_user_pages`) wasn't traced.

### H200 bound re-run of the published rows (2026-10-24, `job-20261024T171244Z`)

Same host, same day. "Unbound" = the published launch (no NUMA policy, balancing on). "Bound" = `numactl --cpunodebind=0 --preferred=0`, the GPU0-node launch that `run.sh` now uses (`autorun/hugepage/published_rows_bound_job.sh`, DSE `31db0b7`). Avg step unless noted.

| Row | Published | Unbound pageable -> pinned (speedup) | Bound pageable -> pinned (speedup) |
|---|---|---|---|
| (1) Model-tensor ZeRO-3, Qwen3-8B, seq 4096, steps 10 | 3.40x (13.583 -> 3.998 s) | 11.78 -> 4.06 s (**2.90x**) | 10.46 -> 3.71 s (**2.82x**) |
| (2) Activation checkpoint, Qwen3-8B, seq 65536, steps 10 | 1.19x (29.990 -> 25.303 s) | 34.89 -> 27.17 s (**1.28x**; min 31.21 -> 27.09) | 30.68 -> 26.78 s (**1.15x**) |
| (3) Saved-activation, widened, credits 1, prefetch 2, seq 65536, steps 10 | 3.80x (125.345 -> 33.002 s) | 147.9 -> 33.1 s median (**4.46x**) | 91.5 -> 32.3 s median (**2.83x**) |
| (4) H2D/D2H 256 MiB, median of 3 reps | 5.47x H2D, 3.35x D2H | H2D 10.23 -> 55.40 (5.42x); D2H 16.11 -> 54.90 (3.41x); rep 1 outlier 8.16 / 14.94 | H2D 10.23 -> 55.39 (5.41x); D2H 17.31 -> 54.94 (3.17x) |

Reading:
- **Pinned times are stable across placements** (MT 4.06 vs 3.71 s, ACT 27.2 vs 26.8 s, SAO 33.1 vs 32.3 s). Pinned is ~0.3-1% faster bound, and about 1-3% below the published pinned values for ACT/SAO.
- **Pageable times are what placement changes.** Unbound, ACT pageable at 64K had ~16.8M minor faults/step (NUMA hinting faults, 15.9M), and SAO pageable had a 1.5 s arm spread (0.1 s bound). The unbound pageable baseline is therefore not reproducible; the bound one is.
- **The published speedups do not hold under bound placement:** SAO 3.80x -> 2.83x, MT 3.40x -> 2.82x, ACT 1.19x -> 1.15x. The 2026-10-12 MT re-runs (2.8-2.96x) already said this for MT. SAO is the largest change, and is driven by the pageable arm, not the pinned arm.
- **H2D/D2H:** pinned DMA is unchanged by placement. Pageable D2H is ~7% higher bound (17.31 vs 16.11 GB/s median), and the bound reps have no outlier.

**Saved-activation sweep 8K–32K, bound vs unbound (`job-20261026T133233Z`, new host after recycle, `autorun/hugepage/sao_sweep_bound_job.sh`), medians:**

| seq | unbound pageable -> pinned (speedup, arm spread) | bound pageable -> pinned (speedup, arm spread) |
|---|---|---|
| 8K | 20.61 -> 5.72 s (3.60x, 5.42 s) | 16.16 -> 5.32 s (**3.03x**, 0.29 s) |
| 16K | 31.62 -> 8.48 s (3.73x, 1.25 s) | 26.47 -> 7.98 s (**3.32x**, 0.37 s) |
| 32K | 75.49 -> 15.15 s (4.98x, 2.15 s) | 47.26 -> 14.53 s (**3.25x**, 0.25 s) |

Published (unbound, `20261011T171729Z`): 3.08x / 4.24x / 4.36x. The pattern matches 64K: pinned moves 4-8% and pageable 16-38%, and the unbound arm spread is 3-19x larger.

**Recommendation for the blog:** quote the bound column with the placement stated, and keep the unbound column as a footnote showing NUMA-balancing cost. Do not present 3.80x or 3.40x as current results.

### Required (blocks publish)

| Row | Status | Evidence |
|-----|--------|----------|
| Model-tensor Qwen3, B60 | missing | — |
| Activation checkpoint workload, Qwen3, B60 (or engine miss: commit + error) | missing | — |
| H2D/D2H B60 `--skip-native-register` | missing | — |
| Saved-activation, Qwen3, B60 (or engine miss: commit + error) | missing | Same ID as B60 model-tensor, batch 1 × seq 2048, `--offload-optimizer --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2`. Required as of 2026-10-21. |
| Single-device unbound-vs-bound pair per workload, Ascend 910B and B60 | **Ascend 910B collected**; B60 missing | Bound to node 0's cores and memory: DeepSpeed's launcher (`--bind_cores_to_rank --bind_core_list=0-39`) for model-tensor, activation, saved-activation, and the single-device copy. The NPU PCI devices and their root ports report numa_node=-1, and ascend-dmi reports CPU Affinity 0-39 for every NPU die, so there is no per-die node. Model-tensor Qwen3-4B 1.31x (6K), Qwen3.5-4B 1.30x (4K); activation checkpoint Qwen3-4B 1.02x (128K packed 4K, native pin), Qwen3.5-4B 1.01x (72K dense, native pin); saved-activation Qwen3-4B 12K 1.21x, Qwen3.5-4B 12K 1.19x; copies pageable vs native at 4 KiB pages: single 4.2x / 1.6x, eight-die 5.2x / 3.5x; 2M pageable 59.69/43.16 and 39.77/37.27 GB/s is real but not a same-page pin speedup. |
| Multi-device optimizer offload (pin × launch × threads), Ascend 910B and B60 | **Ascend 910B collected 2026-12-08**; B60 missing | 8 NPU dies; Qwen3-14B 8K 1.11 / 1.02 / 1.58 / 1.81, Qwen3.5-9B 24K 1.05 / 1.02 / 1.22 / 1.28 (Pinning / NUMA / threads / All; Pinning is untuned / pinned-unbound). |
| Multi-device activation checkpoint offload (capacity wall; pin × placement), Ascend 910B and B60 | **Ascend 910B collected 2026-12-08**; B60 missing | 8 NPU dies; Qwen3-4B 76K 1.02 / 1.01 / - / 1.02, Qwen3.5-4B 64K 1.01 / 1.00 / - / 1.01 (Pinning / NUMA / threads / All). |
| Multi-device saved-activation offload (capacity wall; pin × placement), Ascend 910B and B60 | **Ascend 910B collected 2026-12-08**; B60 missing | 8 NPU dies; Qwen3-4B 8K 1.16 / 1.21 / - / 1.58, Qwen3.5-4B 8K 1.34 / 1.25 / - / 1.57 (Pinning / NUMA / threads / All). |
| Model-tensor Qwen3-8B, H200 | **have (headline, per BLOG_PLAN.md's required-SKU table)** | `job-20260928T140704Z` (steps=10, cleaner sample; supersedes steps=4 `job-20260928T131344Z`). ZeRO-3 param+optim CPU offload, batch 1 × seq 4096 (realistic context, supersedes the earlier seq-512 shape). 13.583→3.998 s (**3.40×**, 302→1025 tok/s), CPU 137.31 GB, GPU 38.88 GB. Speedup is stable/mildly increasing across seqlen — same job also ran seq 2048 (2.90×, steps=10); earlier steps=4 runs (seq 4096 3.26×, seq 2048 2.82×, and the original `job-20260925T223201Z` seq 512 2.89×) land in the same ~2.8–3.4× band. Pinned step time stays ~flat (~4.0 s) across shapes while unpinned scales with seqlen, consistent with the gap being driven by per-layer weight-gather transfer, not compute. Re-run on 2026-10-12 (no new flags) landed at ~2.8-2.96x instead of 3.40x — isolated to environmental drift on the shared node, not a code regression (see new section below), so 3.40x is kept here as a valid historical snapshot. |
| Model-tensor Qwen3-4B/8B + act-mem-opt, H200 | **have (secondary capability aside, not headline)** | New capability: `--act-mem-opt`/`--tiled-mlp`/`--gradient-checkpointing` added to `model_tensor_offload/bench.py` (default off; existing invocations unaffected). seq=4096 and seq=65536 sweep across Qwen3-4B/8B in "H200 model-tensor offload + act-mem-opt" below. Qwen3-8B stays the required/headline model-tensor figure per BLOG_PLAN.md's required-SKU table; Qwen3-32B was measured (see memory for the raw numbers) but dropped from blog messaging. |
| Activation checkpoint workload, Qwen3-8B, H200 | **have** | `job-20260926T165140Z` exit 0. Pitch: **64K capability**. Batch 1. Liger + TiledMLP + fused linear CE. At 64K: 29.990 → 25.303 s (**1.19×**, 44.66 GB, 17.5 GB act DMA). |
| H2D/D2H H200 | **have (remeasured 2026-10-23)** | `job-20261023T131838Z`, 4/64/256/1024 MiB, 3 reps, host buffer written before timing (`h2d_d2h/bench.py` now does this by default; `--no-touch` reproduces the old behavior). 256 MiB, unbound, H2D / D2H GB/s: pageable **10.13 / 16.38**; torch 55.40 / 54.92; native-unregistered 10.15 / 16.07; native-registered **55.40 / 54.93**. Pageable H2D depends on size: ~16 GB/s at 4-64 MiB, ~10 GB/s at 256 MiB and above. Native-unregistered (mlock only) is pageable-class at every size. **Superseded:** `job-20260925T211614Z` reported pageable H2D 20.76, read from the zero page because the buffer was never written. That also produced the false "native-unregistered H2D 9.72 is worse than pageable" note. |
| Saved-activation, Qwen3-8B, H200, widened-scope credits=1 | **have (dataset of record, confirmed 2026-10-20)** | `job-20261011T171729Z`. **Widened whole-decoder-layer scope** (`--offload-modules` default; supersedes narrow MLP-only scope), `--offload-tensors -1` (unlimited; K=1/2/3 capping found to be a negative result — raises peak HBM via always-resident fallback), ZeRO-2 CPU AdamW (`--offload-optimizer`), seq 8192/16384/32768/65536. `--credits 1` ablation: 8-10% HBM savings at seq≥32768 vs `--credits 2`, negligible step-time cost (±2.3%). seq≥32768 uses seq-extrapolated calibrated discovery (`--discover-calib-seqs 4096 8192`). Explicit decision: stop the seqlen sweep at seq64k. |
| Model-tensor, Qwen3.5-9B, H200 | **have (required, own chart)** | rerun `job-20261107T043012Z`, batch 1 × seq 4096, `fla` and `causal-conv1d` installed. Bound 11.36 → 4.10 s (**2.77×**); unbound 13.39 → 4.56 s (**2.94×**). GPU peak 53.68 GB. The pre-`fla` run is withdrawn (NaN-affected). |
| Activation checkpoint workload, Qwen3.5-9B, H200 | **have (required, own chart)** | `job-20261016T193445Z` (`fla` rerun). 8K **1.85×** (8.661→4.675 s, 33.33 GB), 16K **1.80×** (10.661→5.926 s, 35.48 GB), 32K **1.52×** (13.340→8.763 s, 39.77 GB), 64K **1.25×** (20.807→16.671 s, 55.71 GB). Do not use `20261016T162911Z` (pre-`fla`, about 9× slower). |
| Saved-activation, Qwen3.5-9B, H200 | **have (required, own chart)** | rerun `job-20261107T202125Z`, same settings as the Qwen3-8B row (widened scope, `--offload-tensors -1`, `--credits 1`, `--prefetch 2`). Bound / unbound speedup: 2K **2.43×** / 2.42×; 4K **2.72×** / 2.68×; 8K **3.10×** / 3.58×; 16K **3.45×** / 3.91×; 32K **3.72×** / 4.61×; 64K **3.73×** / 5.41×. Peak HBM not re-extracted from the rerun. Earlier runs for this row are withdrawn (NaN-affected). The uncalibrated 16K OOM is `job-20261017T153604Z`. |
| Saved-activation `--prefetch 1` ablation, H200, seq 64K | have (not the headline) | Qwen3-8B `job-20261018T110757Z`: 3.80× → 4.28×, pinned 33.00 → 37.06 s (+12.3%), HBM 125.10 → 97.88 GB (−22%). Qwen3.5-9B ablation withdrawn (NaN-affected run), not re-run. M=1 is a memory-headroom lever with a latency cost, so the published rows keep M=2. |
| Dynamic `offload_states()`/`reload_states()`, Qwen3.5-9B, 8×H200 | have (extra, not in `BLOG_PLAN.md`) | `job-20261019T134229Z`, `dynamic_tensor_offload/bench.py` (harness removed from the branch in DSE `7e76ba7`; recover from history), real `torchrun` world_size=8, ZeRO-3, batch 4 × seq 512, offloads hp_params + optim_states only. 12.51 GB/GPU offloaded, GPU peak 46.30 GB. Transfer (reload+offload) 10.842 → 5.029 s (**2.16×**). Unlike every other row here it truly shards; others run `WORLD_SIZE=1`. |
| Saved-activation, Qwen3-8B, H200, K=1/2/3 (narrow scope, superseded) | historical | `job-20261007T215537Z`. Old narrow (MLP-only) `--offload-modules` scope, old K=1/2/3 cap. ZeRO-2 CPU AdamW (`--offload-optimizer`), seq 4096. K=1/2/3: 2.00× (7.222→3.616 s) / 2.09× (7.722→3.697 s) / 2.20× (8.268→3.763 s). Pin also pins the optimizer host buffers. Qwen3.5-9B from the same job is optional, not a gate. Kept for history only; not the figure to publish. |
| Model-tensor Qwen3-4B, Ascend 910B4 | **have** | Single Ascend 910B4, 29.5 GiB HBM usable (32 GiB physical). ZeRO-3 CPU param+optim. Batch 1 × seq 1024: **1.85×** (21.26→11.48 s, 48→89 tok/s). Batch 1 × seq 2048: **1.47×** (19.32→13.16 s, 106→156 tok/s). Source table has no job id. Seq 2048 unpinned step time is lower than seq 1024; report the table as measured. |
| Activation checkpoint workload, Qwen3-4B, Ascend 910B4 | **have** | ZeRO-2 CPU AdamW + Liger/TiledMLP. Batch 1 × seq 8192: **1.23×** (15.44→12.60 s). |
| Activation checkpoint workload, Qwen3.5-4B, Ascend 910B4 | have (required, own chart) | ZeRO-2 CPU AdamW + Liger fused-linear-CE + TiledMLP + fused CE (recipe C). Batch 1 × seq 8192: **1.08×** (92.58→85.85 s). Different architecture from Qwen3-4B (table labels 4.2B vs 4.0B). Keep off the Qwen3 chart. |
| H2D/D2H, Ascend 910B4 | **have** | 256 MiB, native-registered vs pageable. H2D **4.01×** (6.48→25.97 GB/s). D2H **3.95×** (6.71→26.49 GB/s). Not `cudaHostRegister` and not the B60 Torch/XPU arm. Do not plot next to H200. |
| Saved-activation, Qwen3-4B, Ascend 910B4 | **have (2026-10-16, supersedes prior named-limitation status)** | Credit-bounded saved-tensor-hook offload, no rematerialization, widened whole-decoder-layer scope, `--credits 1`, ZeRO-2 CPU AdamW. Batch 1 x seq 2048: **1.14x** (9.48->8.34 s). Source table has no job id. |
| Model-tensor, GH200 | missing | Not in `ds-pin-Xinyu-experiment.pdf`. Optional as of 2026-10-20; does not block publish. |
| H2D/D2H, GH200 | **have** | `galleon` GPU0, node 0, 256 MiB chart (`ds-pin-Xinyu-experiment.pdf` p.18). H2D GB/s pageable / native-unregistered / torch / native-registered: 4 MiB 196 / 189 / 262 / 294; 64 MiB 360 / 337 / 370 / 355; 256 MiB 366 / 358 / 383 / 357. D2H: 4 MiB 180 / 181 / 263 / 263; 64 MiB 284 / 285 / 295 / 295; 256 MiB 293 / 294 / 297 / 297. Large copies differ by under 4%. At 4 MiB, pinned is 1.3–1.5×. mlock-only tracks pageable. Separate nsys point (p.19, 256 MiB): H2D pageable/pinned 351/350, D2H 296/297; single-thread CPU copy 14.6 GB/s; pageable sometimes stalls 4–20 ms. Do not plot next to H200. |
| Activation checkpoint, Qwen3-8B, GH200 | **have** | Slide label Recipe C + ZeRO-2 CPU AdamW. Batch 1. One arm each. The slide does not state Liger or `--act-mem-opt`. 8K: 3.56→3.40 s (**1.05×**), HBM 27.3 GB both. 16K: 5.29→5.29 s (**1.00×**), 29.8 GB. 32K: 10.43→10.29 s (**1.01×**), 34.6 GB. |
| Saved-activation, Qwen3-8B, GH200 | **have** | K=-1, N=2, ZeRO-2 CPU AdamW, batch 1. Median of two arms each. 8K: 3.52→3.08 s (**1.14×**), HBM 30.9→32.6 GB. 16K: 4.93→4.38 s (**1.13×**), 38.1→41.5 GB. 32K: 9.38→8.05 s (**1.17×**), 57.4→64.2 GB. No-offload at 8K: 3.13 s, 88.6 GB. Pinned HBM is not lower than pageable at 16K/32K. Host note: SAO at 32K pins 238 GB with 29 GB left on node 0. |
| Saved-activation ablations, GH200 | have (not the headline) | Pinned. K=1: 8K 3.03 s / 82.0 GB, 16K 4.28 s / 139.1 GB, 32K GPU OOM. credits=1 (N=1): 8K 3.33 s / 30.9 GB, 16K 4.59 s / 38.1 GB, 32K 8.28 s / 57.4 GB (1.7 GB less HBM at 8K and 6.8 GB less at 32K than N=2). K=1 is the same negative result as on H200: uncapped tensors stay resident. |
| GH200 overlap microbench | have (mechanism, not a publish row) | 2 GiB D2H, ~10 ms spin, median of 7, `pgoverlap.cu`. Compute alone 10.2 ms. Kernel then copy: pageable 10.4 ms, pinned 10.2 ms. Copy then kernel: pageable 39.9 ms serialized, pinned 10.2 ms. Copy from another thread: pageable 25.0 ms (issuing thread blocked 24.9 ms), pinned 10.9 ms. |
| Model-tensor Qwen3.5-4B, Ascend 910B4 | have (required, own chart) | Batch 1 × seq 512: **1.32×** (14.45→10.95 s, 35→47 tok/s). Batch 1 × seq 1024: **1.29×** (17.95→13.95 s, 57→73 tok/s). Different architecture from Qwen3-4B (table labels 4.2B vs 4.0B). Keep off the Qwen3 chart. |

### Diagnostic only (not the activation checkpoint workload)

GPU-AdamW activation-pin-only (`130057Z`, `121302Z`) and ZeRO-2 CPU AdamW without `--act-mem-opt` (`145043Z`) are not the activation checkpoint workload. Do not plot them.

| Row | Job | What it isolates |
|-----|-----|------------------|
| Saved-activation, momentum-free SGD | `024322Z` | Activation-pin-only. Superseded as the published figure by ZeRO-2 CPU AdamW `215537Z`. 8B seq 4096: 1.87× / 2.88× / 3.52×. 9B seq 2048: 1.43× / 1.87× / 2.30×. |

### H200 activation checkpoint workload (`165140Z`)

Lead with **64K fits**. Pin/pageable wall time is secondary. Say “longest demonstrated sequence length,” not “maximum possible.”

| model | 8K | 16K | 32K | 64K | 96K | 128K |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1.71× (7.456 → 4.357 s), 32.76 GB | 1.56× (9.050 → 5.816 s), 32.76 GB | 1.43× (14.946 → 10.427 s), 34.58 GB | **1.19× (29.990 → 25.303 s), 44.66 GB** | 1.17× (57.189 → 48.735 s), 57.64 GB | 1.09× (85.903 → 78.895 s), 70.63 GB |

Do not attribute 64K (or 8K 1.71×) solely to activation DMA. The activation checkpoint workload is checkpoint offload plus ZeRO-2 CPU AdamW plus tiled/fused kernels.

96K/128K (`job-20260928T140704Z`, steps=10; supersedes the noisier steps=4 probe `job-20260928T132833Z`, which had shown a non-monotonic 96K bump to 1.35× — that was a small-sample artifact) both ran successfully well under H200's ~140 GB capacity, extending the demonstrated range past 64K. The pin/pageable ratio now decreases monotonically with seqlen (1.19×→1.17×→1.09×): as sequence length grows, compute increasingly dominates the step and the activation-DMA saving becomes a shrinking fraction of it. Still lead the blog claim with 64K as the "capability" headline, matching saved-activation's 64K capacity ceiling so both remat workloads share one sequence range (decision 2026-11-05); 96K/128K are evidence the mechanism keeps working further out, not a new headline number.

Qwen3.5-9B from this job was pre-`fla` and is superseded — see the Qwen3.5-9B section below.

**Canonical Qwen3-8B 64K number: 1.19× (`165140Z`).** Two other 64K measurements exist with the same recipe. `job-20260930T173721Z` gave 1.23× (27.17 s pinned, 50.56 GB) and is the baseline for the sao-vs-ckpt comparison in memory. The `job-20261016T193445Z` regression re-run gave 1.34×. That spread is node drift; cite 1.19× in the blog and do not mix the three.

### H200 model-tensor offload + act-mem-opt (new capability, 2026-10-12)

`model_tensor_offload/bench.py` gained `--act-mem-opt`/`--tiled-mlp`/`--gradient-checkpointing` (ported
from `activation_offload/bench.py`'s proven wiring, deduped into `common.py`; all three default `False`,
so every existing invocation — including the published 8B 3.40x figure above — is unaffected unless passed
explicitly). One behavior change applies even with the new flags off: the `--model` branch's loss moved
from `logits.sum()` to a real `labels=ids` cross-entropy, since `logits.sum()` always forces full-logits
materialization and would defeat the fused-CE path.

**Regression check on the existing 8B/seq4096/no-new-flags config — resolved, not a code regression.**
Re-running the published headline config 5 times gave 2.96x/2.87x/2.89x/2.82x/2.89x — a tight cluster, not
noise bouncing toward 3.40x. The gap is entirely in the unpinned arm (pinned stays ~4.0-4.13s across every
run). A back-to-back A/B (old `logits.sum()` loss vs new `labels=ids` loss, same job, same node) gave
11.658s/2.82x vs 11.779s/2.89x — statistically indistinguishable, ruling out the loss-function change as
the cause. The 3.40x figure is a valid snapshot from a different day's node conditions (cluster
load/thermal/driver state on the shared H200), not an error; today's node reproducibly gives ~2.8-2.96x
for that exact config.

**Capacity sizing.** Single-arm pinned probes (seq 2048/8192/16384, act-mem-opt+tiled-mlp+gc on) showed
peak scales linearly with seq (4B ~0.284 GB/1K tok, 8B ~0.320), extrapolating to ~25.7/29.0 GB at
seq=65536 for 4B/8B — comfortably under the ~140 GB H200 budget. The real sweep below mostly confirmed the
extrapolation, though 8B overshot at seq=65536 by ~20% (34.75 GB actual vs ~29.0 GB predicted) —
bigger than "slightly above" suggests, and comparable to the dropped Qwen3-32B datapoint's ~16%
overshoot (raw numbers in memory, not reproduced here). Treat this slope as a rough sizing check,
not a tight bound, past seq=16384.

**seq=4096 sweep** (act-mem-opt + tiled-mlp + gradient-checkpointing on, ZeRO-3 param+optim CPU offload):

| model | step_avg unpinned | step_avg pinned | speedup | gpu_peak_gb |
|---|---|---|---|---|
| Qwen3-4B  | 6.292s  | 2.370s  | 2.65x | 8.24 |
| Qwen3-8B  | 13.662s | 4.177s  | 3.27x | 9.37 |

**seq=65536 sweep** (same flags):

| model | step_avg unpinned | step_avg pinned | speedup | gpu_peak_gb |
|---|---|---|---|---|
| Qwen3-4B  | 26.720s  | 22.192s | 1.20x | 25.63 |
| Qwen3-8B  | 34.993s  | 26.404s | 1.33x | 34.75 |

**Finding: pinning speedup is seqlen-dependent once act-mem-opt is on.** At seq=4096 speedup is ~2.65-3.27x
(close to the no-flags 2.8-2.96x baseline above); at seq=65536 (same flags, same models) it collapses to
~1.2-1.33x. Confirmed to be a pure seqlen/compute-dilution effect, not an act-mem-opt-on/off artifact —
with tiled MLP/CE compute now scaling with seq, per-step compute increasingly dominates over the fixed
per-step param/optimizer H2D transfer that pinning speeds up, so pinning's *relative* benefit shrinks even
though it still helps in absolute terms (e.g. 8B: ~8.6s/step saved either way). Legitimate, expected
tradeoff for the writeup, not a bug.

**Decision (2026-10-12), after reading `BLOG_PLAN.md` in full:** keep **Qwen3-8B** as the published
model-tensor headline (quick-reference table above). `BLOG_PLAN.md`'s "Required to publish" table
explicitly pins the high-end-CUDA model-tensor row to Qwen3-8B (or 4B), and the B60 rows can
only ever use small IDs (0.6B/1.7B) — so a 32B figure has no cross-SKU partner and would orphan the
required three-SKU pin-vs-pageable comparison the blog is built around. **Qwen3-32B dropped from blog
messaging entirely (2026-10-12)** — the act-mem-opt capability story above now stays scoped to
Qwen3-4B/8B only. The raw Qwen3-32B seq=4096/seq=65536 numbers were measured and remain in local
project memory if needed later, but are not part of this doc or the blog.

### Qwen3.5-9B (required, own chart)

**Bound re-run (2026-11-07, model-tensor `job-20261107T043012Z`, saved-activation `job-20261107T202125Z`), `numactl --cpunodebind=0 --preferred=0`, single runs:**

| workload | bound pageable -> pinned (speedup) | unbound pageable -> pinned (speedup) |
|---|---|---|
| model-tensor, seq 4096 | 11.36 -> 4.10 s (2.77x) | 13.39 -> 4.56 s (2.94x) |
| saved-activation, 2K | 9.71 -> 4.00 s (2.43x) | 10.72 -> 4.43 s (2.42x) |
| saved-activation, 4K | 12.87 -> 4.74 s (2.72x) | 13.83 -> 5.17 s (2.68x) |
| saved-activation, 8K | 19.29 -> 6.22 s (3.10x) | 23.71 -> 6.63 s (3.58x) |
| saved-activation, 16K | 31.79 -> 9.22 s (3.45x) | 37.92 -> 9.71 s (3.91x) |
| saved-activation, 32K | 57.45 -> 15.45 s (3.72x) | 73.95 -> 16.04 s (4.61x) |
| saved-activation, 64K | 108.53 -> 29.08 s (3.73x) | 162.43 -> 30.04 s (5.41x) |

- **16K and above need calibrated discovery on Qwen3.5-9B** (`--discover-calib-seqs 4096 8192` from seq >=16384, not >=32768 as for Qwen3-8B). The uncalibrated 16K run `job-20261017T153604Z` OOMed in discovery.
- Pinned time barely moves between bound and unbound. The pageable arm drops when bound, so the 32K and 64K speedups fall from 4.61x and 5.41x to 3.72x and 3.73x.
- The earlier Qwen3.5 bound runs and their repeats are withdrawn (NaN-affected).

Required per `BLOG_PLAN.md` (2026-10-18). Do not cite these beside Qwen3-8B as a size comparison. **Only cite numbers from runs with `fla` + `causal-conv1d` installed** (`job-20261016T193445Z` onward). Earlier Qwen3.5-9B numbers measure a missing-package fallback.

**Model-tensor, Qwen3.5-9B:** the pre-rerun run is withdrawn (NaN-affected). Current numbers are the 2026-11-07 rerun in the Qwen3.5-9B bound table above. Batch 1 × seq 4096 matches the Qwen3-8B headline methodology. Root cause of the GPU-peak gap, and its fix, are in the update below.

**Update (2026-10-16, `job-20261016T193445Z`) — root cause of the pre-fla GPU-peak gap found and fixed.** Qwen3.5-9B's hybrid layers (`qwen3_next` architecture) dispatch `chunk_gated_delta_rule` and `causal_conv1d_fn`/`causal_conv1d_update` through `transformers`' `use_kernel_func_from_hub_with_fallback`, which needs the `fla` (flash-linear-attention) and `causal-conv1d` packages for a fused kernel and otherwise silently falls back to a pure-PyTorch chunked implementation. Neither package was installed in the `torch214` env — confirmed via `is_new_implementation=False` on `torch_chunk_gated_delta_rule`'s closure before the fix. Installed both (`pip install flash-linear-attention causal-conv1d`; confirmed `fla 0.5.2`, `causal_conv1d 1.7.0`, `is_new_implementation=True` after) and re-ran: 13.718 → 4.507 s (**3.04×**), offload unchanged (150.10 GB, by construction), **GPU peak is now 53.68 GB** (the pre-fla value is withdrawn; it came from a NaN-affected run). Against 8B's 38.88 GB, that's **1.38×** for 1.12× more params — still somewhat disproportionate, but no longer wildly so. The dominant driver of the pre-fla gap was the missing `fla`/`causal-conv1d` dependency, not an inherent architectural cost.

**Activation checkpoint workload, Qwen3.5-9B (8K/16K/32K/64K), re-measured with real Liger FLCE:** `job-20261016T162911Z` (`ACT_MEMOPT_Qwen3.5-9B_s*_EXIT=0`, all 4 exit 0). Same recipe as 8B this time -- `liger_qwen3_5, liger_fused_linear_ce, tiled_mlp:Qwen3_5MLP, flash_attn_2_if_available` -- superseding the prior confounded numbers (which silently fell back to tiled fused CE because the old liger-kernel's `apply_liger_kernel_to_qwen3_5` didn't accept `fused_linear_cross_entropy`). New: 1.42× (7.852→5.545 s, **33.33 GB**) / 1.20× (17.390→14.507 s, **35.48 GB**) / **1.21×** (54.342→44.827 s, 46.29 GB) / 1.07× (162.436→151.599 s, 71.57 GB). Compare to the old (confounded) numbers: 1.42×/35.82 GB, 1.22×/35.82 GB, 1.05×/46.29 GB, 1.08×/71.57 GB. Net effect of real Liger FLCE: 8K and 16K GPU peak drop ~2.5 GB and ~0.3 GB; 32K speedup jumps from 1.05× to 1.21× (the one seqlen where it clearly mattered); 64K is within noise of the old number. So the Liger-availability confound was real but modest in practice for most seqlens here -- it is **not** the dominant explanation for 9B's steeper step-time/memory scaling vs 8B (e.g. 64K pinned step is still ~5.6× 8B's 27.102 s, memory jump 32K→64K is still ~2.3× 8B's); that scaling gap persists with matched kernels on both sides and is a real architectural difference (9B's hybrid gated-delta-rule layers), not a kernel-availability artifact. Qwen3-8B was re-run in the same job as a regression check and landed at 1.96×/1.74×/1.48×/1.34× (8K/16K/32K/64K) -- same recipe, within the node's day-to-day drift band seen elsewhere in this doc, not a code regression.

**Update (2026-10-16, `job-20261016T193445Z`): the "real architectural difference, not a kernel-availability artifact" conclusion directly above was wrong.** It was a second, larger kernel-availability artifact -- same root cause as the model-tensor GPU-peak gap in the Qwen3.5-9B model-tensor section above: `fla` (flash-linear-attention) and `causal-conv1d` were never installed in the `torch214` env, so Qwen3.5-9B's hybrid gated-delta-rule/causal-conv1d layers ran an unoptimized pure-PyTorch fallback for every Qwen3.5 number in this doc up to this point. Installed `fla 0.5.2` + `causal_conv1d 1.7.0` (confirmed `fla_kernel_active: True`) and re-ran all 4 seqlens: 1.85× (8.661→4.675 s, 33.33 GB) / 1.80× (10.661→5.926 s, 35.48 GB) / 1.52× (13.340→8.763 s, **39.77 GB**, down from 46.29 GB) / 1.25× (20.807→16.671 s, **55.71 GB**, down from 71.57 GB). The pageable-arm step time at 64K dropped from 162.436 s to 20.807 s -- a **7.8× reduction from the fla/causal-conv1d install alone**, independent of pin vs pageable. Qwen3.5-9B's 64K pageable step (20.807 s) is now *faster* than Qwen3-8B's (36.433 s), and GPU peak (55.71 GB vs 8B's 50.56 GB) is within 1.10× despite 1.12× more params -- essentially matched. **Do not cite the pre-fla numbers in this paragraph, or the pre-fix GPU-peak ratio in the model-tensor section, as evidence of an inherent Qwen3.5-9B cost** -- they measure a missing-package bug, not the architecture.

An earlier ZeRO-2 CPU AdamW run without `--act-mem-opt` OOMed Qwen3.5-9B at 64K in cross-entropy (`145043Z`). That run is not the activation checkpoint workload. It is consistent with CE being the expensive part for 9B.

**Saved-activation offload (widened whole-decoder-layer scope, `--credits 1`), Qwen3.5-9B:** the earlier Job B run is withdrawn (NaN-affected). Current numbers are the rerun `job-20261107T202125Z` in the Qwen3.5-9B bound table above. Settings match the Qwen3-8B dataset-of-record methodology (`job-20261011T171729Z`): `--offload-tensors -1` (unlimited), ZeRO-2 CPU AdamW (`--offload-optimizer`), batch 1, `--credits 1`, `--prefetch 2`. The seq 16384 uncalibrated OOM is `job-20261017T153604Z`, and the calibration threshold is seq ≥16K.

### H200 host page size (transparent huge pages) and NUMA — 2026-10-23

Prompted by Ascend 910B4: pageable H2D is ~6.4 GB/s on 4K pages and ~23 GB/s on 2M pages, close to pinned (microbench only). Plan and scripts: `autorun/hugepage/` (`PLAN_hugepage_h200.md`). The pod's THP mode is `madvise` and `/sys` is read-only, so the 2M condition is requested per process: `THP_MEM_ALLOC_ENABLE=1` (torch CPU allocations) plus `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` (DeepNVMe `posix_memalign`, i.e. native pinned buffers). Both pageable and pinned buffers get 2M pages (2x2 page x pin design). Coverage was verified from `/proc/<pid>/smaps`: 99%+ in every 2M arm, 0% at 4K. Torch `cudaHostAlloc` pins stay 0% (control).

**Microbench (`job-20261023T131838Z`): no effect.** 256 MiB, NUMA-bound, 4K -> 2M: pageable H2D 10.30 -> 10.39, D2H 17.31 -> 17.33 GB/s; native-registered 55.40 -> 55.54 / 54.97 -> 55.30. All sizes (4-1024 MiB), bound and unbound, are within run-to-run noise. CUDA pageable copies go through the driver's pinned staging buffer, so page count does not set the bandwidth. The Ascend effect does not transfer to H200.

**E2E, Qwen3-8B (same job), average step time, 4K -> 2M:**

| workload | pageable | pinned | pin speedup |
|---|---|---|---|
| model-tensor, bs1 x seq 4096, steps 10 | 11.99 -> 10.75 s (-10.4%) | 4.04 -> 4.00 s (-1.1%) | 2.97x -> 2.69x |
| activation checkpoint, bs1 x seq 8192, steps 4 | 8.50 -> 7.78 s (-8.5%; -2.5% by min step) | 4.52 -> 4.48 s (-1.0%) | 1.88x -> 1.74x |
| saved-activation, bs1 x seq 8192 | 18.81 -> 16.64 s (-11.5%) | 5.71 -> 5.53 s (-3.3%) | 3.29x -> 3.01x |

Microbench bandwidth did not move, so the pageable e2e gain is CPU-side, not DMA.

**Follow-up (`job-20261023T145721Z`, steps 10, activation checkpoint repeated twice, interleaved 4K/2M, per-arm `minflt` sampled from `/proc/<pid>/stat`):** the gain is mostly fewer slow outlier steps, not a faster typical step.

| run | pageable avg 4K -> 2M | pageable **min** 4K -> 2M | pinned min 4K -> 2M | pin speedup by min |
|---|---|---|---|---|
| activation checkpoint s8192, rep 1 | 8.97 -> 7.56 s (-15.7%) | 7.50 -> 7.49 s (-0.1%) | 4.46 -> 4.31 s (-3.3%) | 1.68x -> 1.74x |
| activation checkpoint s8192, rep 2 | 8.68 -> 7.66 s (-11.8%) | 7.64 -> 7.57 s (-0.9%) | 4.47 -> 4.34 s (-2.8%) | 1.71x -> 1.74x |
| model-tensor s4096 | 11.62 -> 10.84 s (-6.7%) | 10.79 -> 10.67 s (-1.1%) | 3.97 -> 3.88 s (-2.4%) | 2.72x -> 2.75x |

The avg-minus-min gap on the pageable arm is about 1-1.5 s at 4K and about 0.1 s at 2M. Page faults drop about 170x: 88-103M minor faults per arm run at 4K (~580k/s steady) vs 0.5-0.8M at 2M (0.5-1.4k/s). There are no major faults. At 4K, **both arms fault at the same rate** (activation checkpoint pageable 584k/s, pinned 583k/s), so fault count alone does not explain why only the pageable arm benefits. *(Superseded 2026-10-24: the faults are automatic NUMA balancing, in both arms. See “H200 automatic NUMA balancing” below.)* The first job's model-tensor min step did drop 5.5% (11.14 -> 10.53 s), so put the steady-state pageable gain at 0-5%, with most of the average gain coming from removed outlier steps. **Bottom line:** huge pages make pageable step times steadier and trim 0-5% off the typical step. They do not substitute for pinning: pin speedup by min step is unchanged or slightly higher at 2M (2.75x model-tensor, 1.74x activation checkpoint).

**Overlap probe (256 MiB H2D with a ~10.9 ms GEMM on another stream, NUMA-bound):** a pageable `copy_(non_blocking=True)` blocks the issuing thread for the whole copy (27.9 ms issue = 27.9 ms wall, ~9.6 GB/s). Its bandwidth does not drop under concurrent compute, unlike B60. Native-registered issues in 0.017 ms and fully overlaps (11.25 ms total, about the same as the GEMM alone). 2M pages change neither arm.

**NUMA:** H200 GPU0 is on node 0. Binding to it gains 2-6% on pageable D2H and at most 2% on pinned D2H at 1 GiB, far smaller than 910B4's 26% pinned-D2H loss when remote (the 2026-12-14 910B matrix showed at most 3.4%).

**Cross-SKU caveat:** any H2D/D2H number from a bench version that did not write the pageable buffer before timing is suspect (zero-page reads). Ask the Ascend, B60, and GH200 owners whether their pageable H2D arms wrote the buffer first. Ascend's 6.48 GB/s and the GH200 PDF numbers are unconfirmed on this point.

### H200 automatic NUMA balancing — root cause of the 4K fault storm and step jitter (2026-10-24)

**Setup.** The H200 nodes run `kernel.numa_balancing=1` on 2 NUMA nodes (Xeon 8488C, 192 CPUs, ~1 TB per node; GPU0-3 on node 0, GPU4-7 on node 1). Probe: DSE `152e17c` `StepProbe`. Jobs: `job-20261023T221332Z` (per-phase attribution) and `job-20261024T022512Z` (confirmation, on a new host after a node recycle). Script: `autorun/hugepage/hugepage_numa_job.sh`. Workloads: Qwen3-8B, activation checkpoint (ACT) bs1 x seq 8192 and model-tensor (MT) ZeRO-3 bs1 x seq 4096, steps 10.

**Attribution (`221332Z`).** At 4K, faults land in two places:
- The **optimizer step, in both arms**: 0.3-7M faults/step and 10-70 CPU-s of sys time across the CPU Adam threads. This is all of the pinned arm's 4K penalty. MT pinned steps with no optimizer-step faults ran 3.91-3.98 s, the same as at 2M.
- The **backward phase, in the pageable arm only**: 1-1.7M faults/step, partly on `pt_autograd_0`.

The fault pattern drifts over a run, so 4K->2M min-step deltas vary from run to run.

**Confirmation (`022512Z`).** Steady-state minor faults per step equal the host-wide `numa_hint_faults + numa_pages_migrated` to within 0.01M:

| arm (4K) | faults/step | hint + migrated |
|---|---|---|
| ACT pageable | 1.99M | 1.72 + 0.26 |
| ACT pinned | 1.90M | 1.60 + 0.30 |
| MT unpinned | 6.81M | 6.12 + 0.69 |
| MT pinned | 1.63M | 1.39 + 0.23 |

Under `numactl --membind=all`, every arm has 0 faults/step and ~0 sys time. The policy was verified as `bind:0-1` in the arm subprocess. So the "pageable-only backward faults" above are hinting faults too, not freshly allocated copy destinations. DeepSpeed is not re-allocating; the kernel samples and migrates long-lived buffers (including the ~61 GiB of pageable CPU Adam state).

**Step time, avg / min (s), same host and job:**

| | 4K | 4K + `--membind=all` | 2M |
|---|---|---|---|
| MT unpinned | 12.828 / 11.610 | **11.870 / 11.166** | 12.343 / 11.628 |
| MT pinned | 4.062 / 3.851 | **3.781 / 3.699** | 3.999 / 3.896 |
| ACT pageable | 8.881 / 8.462 | 8.813 / 8.779 | **7.636 / 7.417** |
| ACT pinned | 4.661 / 4.394 | 4.673 / 4.626 | **4.513 / 4.460** |

- MT: binding is the best condition for both arms; pinned is 7% faster than 4K and 5% faster than 2M.
- ACT: binding leaves the average unchanged but removes the variance. Pinned max goes 5.12 -> 4.70 s; pageable spread goes from 8.46-9.61 s to 8.78-8.84 s.
- Pin speedup is stable across conditions: ACT ~1.9x, MT ~3.1x. Under binding, average ≈ min.
- One rep per condition, on a different host from the 2026-10-23 jobs (MT unpinned is slower here in every condition). Do not compare absolute times across these jobs.

**Resolved (`job-20261024T032725Z`, `autorun/hugepage/hugepage_act2m_job.sh`): the ACT "2M gain" was NUMA placement, not page size.** ACT Qwen3-8B s8192, page size x placement, balancing off in all conditions. Placement was verified per arm from `/proc/<pid>/numa_maps` (sampler `THP_SAMPLER_NUMA_EVERY=6`). Avg step (s):

| placement | pageable 4K -> 2M | pinned 4K -> 2M |
|---|---|---|
| local: `--cpunodebind=0 --membind=0` (GPU0's node) | 7.226 -> 7.109 (-1.6%) | 4.214 -> 4.192 (-0.5%) |
| remote: `--cpunodebind=0 --membind=1` | 8.790 -> 8.775 | 5.619 (outlier steps; min 5.33) -> 5.310 |
| all: `--membind=all`, CPUs free (~50/50 placement) | 7.383 -> 7.232 | 4.330 -> 4.630 (this arm landed 78% on node 1) |

- **Page size:** with placement fixed, 2M is worth ≤1.6% pageable and ≤0.5% pinned. Microbench at 1 GiB, local: pageable H2D 9.49 -> 9.83 GB/s, D2H 17.3 -> 18.4 GB/s; pinned unchanged.
- **Remote memory:** costs +1.5 s/step pageable and +1.1-1.4 s pinned, almost all in the **optimizer step**: pageable 3.61 -> 5.31 s, pinned 2.19 -> 3.30 s. That is CPU Adam on node-0 CPUs streaming its state from node 1. Backward stays at 3.0-3.2 s.
- **Copies:** pinned DMA is placement-insensitive (55 GB/s local and remote). Pageable H2D at 1 GiB drops 27% when remote (9.49 -> 6.94 GB/s); D2H drops ~2%.
- **The 4.64 s pageable backward is CPU-thread placement (`job-20261024T114211Z`, `autorun/hugepage/numa_place_job.sh`, new host).** CPU on node 1 with memory on node 0 (`--cpunodebind=1 --membind=0`) reproduces `022512Z`'s per-phase signature exactly. Pageable: fwd 0.54 s, bwd 4.63 s (local: 0.42 / 3.15), 10.46 s/step overall because the optimizer step is also remote (5.28 s). Pinned is barely affected in backward (1.75 -> 1.93 s). The staged pageable copies run on the CPU threads, so they slow down when those threads sit on the socket far from the GPU. Pinned DMA does not. The same job's `--membind=all` repeat landed in the slow state again (8.82 s/step, bwd 4.66 s), vs 7.38 s in `032725Z`. So `--membind=all` is a scheduler coin flip for the pageable arm.
- **`--preferred` = `--membind` for local placement:** `--cpunodebind=0 --preferred=0` gives 7.20 / 4.24 s (ACT pageable / pinned), vs 7.16 / 4.22 s with `--membind=0`. It shows 0 faults/step, so a preferred task policy also opts out of NUMA balancing. Unlike bind, it spills to the other node instead of failing when one node is full. MT is placement-insensitive: unpinned 10.49 vs 10.39 s, pinned 3.77 vs 3.78 s for local-preferred vs `--membind=all`. Binding to one node halves the CPU Adam threads (96 of 192), which costs MT's optimizer step what local placement saves in backward.
- **Best condition:** CPU and memory bound to the GPU's node, at plain 4K. Pageable 7.23 s, pinned 4.21 s, ~0.05 s step spread, pin speedup 1.71x. `--membind=all` only disables balancing; placement stays random and swings runs by 0.3-1.5 s.

**Methodology consequence.** Single-device e2e benches: launch under `numactl --cpunodebind=<dev node> --preferred=<dev node>`. The cuda `run.sh` scripts do this from DSE `31db0b7`; npu takes `NUMA_NODE=<n>`. Use `numactl --membind=all` only when the node is unknown (§2a Rule 2). Multi-rank runs must bind each rank to its own device's node, never all ranks to one node. The cuda/npu `run.sh` scripts do this from DSE `895f338`. Published H200 rows measured unbound on `numa_balancing=1` hosts carry this noise; decide per chart whether to re-run them bound (preferred) or footnote them.

**Possible DeepSpeed follow-up (not started):** set an explicit bind mempolicy (`mbind`) on DeepSpeed-allocated offload buffers and the CPU Adam state, so users get this without `numactl`.

### Writer constraints

- Qwen3 and Qwen3.5 are both published. Qwen3.5 always goes on its own chart, never next to Qwen3.
- Model-tensor, activation checkpoint, and saved-activation get equal visual weight, different axes.
- H200 GB/s is supporting only; do not plot next to B60, Ascend, or GH200.
- #8282 is async vs blocking (both pinned). #8283 GB/s was remeasured with a pageable arm here.
- Next: B60 activation checkpoint workload + model-tensor + H2D/D2H + saved-activation, (GH200 model-tensor optional). All H200 rows (Qwen3 and Qwen3.5-9B) are collected. Ascend 910B rows are collected. GH200 H2D/D2H, activation checkpoint, and saved-activation are collected. Do not start `README.md` until B60 model-tensor exists, and B60 saved-activation exist (or B60 activation/saved-activation are named limitations).

### Application (3): saved-activation offload (credit-bounded, no remat) — 2026-09-27/28

Separate algorithm from `activation_offload/` above (checkpoint hidden states with remat). Full spec in `SAVED_ACTIVATION_OFFLOAD_PLAN.md`. **Peer publish application.** Published H200 rows are ZeRO-2 CPU AdamW, widened scope, `--credits 1` (`job-20261011T171729Z` for Qwen3-8B, `job-20261107T202125Z` for Qwen3.5-9B). The narrow-scope `job-20261007T215537Z` K-sweep below is history. Momentum-free SGD is diagnostic only. Ascend 910B and B60 are required (accelerator-agnostic script); the 910B4 rows in this section are historical.

**Phase 2/3 n-sweep validation (`--n-sweep`, N={1,2,4}, K=3, batch 1 × seq 2048):** withdrawn. The results could not be traced to a source job and need a re-run before any claim about credit backpressure is made.

**Phase 4 K-sweep attempt at batch 1 × seq 8192 (`job-20260928T015918Z`) — mostly OOM, only one arm survived:**

| Model | K | Result |
|---|---|---|
| Qwen3-8B | 1 | OOM (`torch.OutOfMemoryError`, ~135.6 GB resident, tried to alloc 4.64 GiB) |
| Qwen3-8B | 2 | OOM (~136.3 GB resident, tried to alloc 4.64 GiB) |
| Qwen3-8B | 3 | **PASS** |
| Qwen3.5-9B | 1 | OOM (~137.2 GB resident, tried to alloc 7.58 GiB) |
| Qwen3.5-9B | 2 | OOM (same signature) |
| Qwen3.5-9B | 3 | OOM (same signature) |

Qwen3-8B K=3 (the only surviving arm): pin_speedup **3.56×** (pageable 4.369 s → pinned 1.226 s median step), `pin_separated=true`, `offloaded_bytes` 21,139,292,160 (≈19.7 GiB, 105 tensors), `r_d2h_over_mlp_span` **0.93 (pageable arm) → 4.06 (pinned arm)** — pinned arm is bandwidth-bound relative to MLP span (r > 1), pageable arm is not (r < 1).

**No-remat HBM ceiling confirmed and now known to bind Qwen3.5-9B at every K, not just Qwen3-8B at K<3** (see `SAVED_ACTIVATION_OFFLOAD_PLAN.md`'s no-remat-ceiling note): lower K keeps more HBM resident since less gets offloaded, so batch 1 × seq 8192 is infeasible for Qwen3-8B below K=3, and infeasible for Qwen3.5-9B at **any** K.

**Seqlen-ceiling sweep below 8192 (`job-20261007T024322Z`, pod `tunji-h200-n1g8-ds-pin-0-s4l9r`, re-recreated env: deepspeed `0.19.8+581ac41bd` editable, transformers `5.16.0.dev0` (git `69a7fb1`), liger-kernel `0.8.4`, flash-attn `2.8.3`) — found a feasible operating point for both models, full K={1,2,3} table at each:**

| Model | seq | K=1 OOM? | K=2 OOM? | K=3 OOM? |
|---|---|---|---|---|
| Qwen3-8B | 4096 | PASS | PASS | PASS |
| Qwen3-8B | 2048 | PASS | PASS | PASS |
| Qwen3-8B | 1024 | PASS | PASS | PASS |
| Qwen3.5-9B | 4096 | OOM | OOM | OOM |
| Qwen3.5-9B | 2048 | PASS | PASS | PASS |
| Qwen3.5-9B | 1024 | PASS | PASS | PASS |

**Feasible-ceiling picks for the real K-sweep table — the largest seqlen where all three K values pass (so the comparison isn't missing arms, unlike the seq-8192 attempt above):** Qwen3-8B at **seq=4096**, Qwen3.5-9B at **seq=2048**. (Qwen3.5-9B's no-remat HBM ceiling binds somewhere between 2048 and 4096 regardless of K, consistent with the "ceiling, not a K effect" diagnosis above.)

The SGD sweep above only located the feasible ceilings. **Published K-sweep** is the same grid with `--offload-optimizer` (`job-20261007T215537Z`, finished 2026-10-08 01:34 UTC, torch `2.9.1+cu130`). ZeRO-2, parameters on GPU, CPU AdamW `lr=1e-4`, optimizer `pin_memory` follows the pin arm. Qwen3.5-9B seq 4096 OOMed again at K=1/2/3 (CUDA OOM, ~138 GiB resident).

| Model | seq | K | pin_speedup | step (pageable → pinned) | offloaded_bytes | r (pageable→pinned) |
|---|---|---|---|---|---|---|
| Qwen3-8B | 4096 | 1 | 1.997× | 7.222 → 3.616 s | 3.28 GiB | 0.808 → 1.262 |
| Qwen3-8B | 4096 | 2 | 2.088× | 7.722 → 3.697 s | 6.56 GiB | 0.910 → 2.526 |
| Qwen3-8B | 4096 | 3 | 2.197× | 8.268 → 3.763 s | 9.84 GiB | 0.932 → 3.810 |
| Qwen3.5-9B | 2048 | 1 | 1.828× | 7.595 → 4.155 s | 1.45 GiB | 0.793 → 1.158 |
| Qwen3.5-9B | 2048 | 2 | 2.033× | 7.975 → 3.923 s | 2.91 GiB | 0.875 → 2.376 |
| Qwen3.5-9B | 2048 | 3 | 2.030× | 8.480 → 4.178 s | 4.36 GiB | 0.905 → 3.356 |

All 15 passing Adam arms `pin_separated=true`. Speedup stays near **2×** as K grows: the CPU Adam step is in both arms, so extra activation bytes move `r` but add little wall-time ratio. Do not quote the SGD 3.52× / 2.30× figures as this result. Do not plot 8B-at-4096 next to 9B-at-2048 as one comparison. seq=1024 Adam rows are in `job-20261007T215537Z.log`.

**SKU split:** H200, Ascend 910B, and B60 are publish gates (above); GH200 is optional.

#### Widened scope, seq-extrapolated discovery, k/credits ablations (H200, `job-20261011T171729Z`) — 2026-10-11

Supersedes the narrow-scope `job-20261007T215537Z` K=1/2/3 table above as the dataset of record for this
application; that job is kept only as historical/superseded (checklist table in §6). This is sao's own
pin-on/off story at the widened scope, not a sao-vs-ckpt-activation comparison (out of scope per
`SAVED_ACTIVATION_OFFLOAD_PLAN.md`).

**Widened `--offload-modules` scope fix.** The narrow default (`r"\.mlp$"`, MLP submodule only) undercounted
eligible saved tensors — attention projections and residuals outside the MLP were never offloaded. Widened to
`r"(?:^|\.)layers\.\d+$"` (whole decoder layer); every published row below uses this scope.

**Discovery-residue / subprocess-isolation fix.** Discovery's own full-residency forward (every candidate
saved-for-backward tensor held resident at once, by design, to catalog it) was leaving resident bytes behind
that leaked into the first measured arm. Discovery now always runs in an isolated subprocess
(`_discover_via_subprocess`) so its one-time resident-memory cost never contaminates a measured arm.

**Seq-extrapolated calibration (`--discover-calib-seqs`).** Discovery's full-residency forward still doesn't
fit in 139.8 GB at seq>=32768 even in isolation. `--discover-calib-seqs LO HI` runs Discovery at two cheap
small seqlens instead and linearly extrapolates `shape`/`stride`/`nbytes` per record to the real target
seq (validated: exact match against a real `--seq 8192 --discover-only` manifest when calibrating from
2048/4096). seq 32768 and 65536 below use `--discover-calib-seqs 4096 8192`.

**K=1-under-widened-scope: negative result.** Capping `--offload-tensors` to 1 under the widened scope OOMs
and gives *worse* HBM than `-1` (unlimited) — the ~20 non-selected eligible tensors/layer per decoder layer
fall back to always-resident instead of being offloaded, raising peak HBM rather than lowering it. This is a
distinct, separately-validated negative result from the old narrow-scope K=1/2/3 table above ("Published
K-sweep"), which should no longer be read as a publish-worthy K sweep — K-capping does not help in either
scope, and under the widened scope it actively hurts.

**`--credits` ablation: the real tuning lever.** With `--offload-tensors -1` (unlimited coverage) held fixed,
halving the forward credit-pool depth (`--credits 1`, down from the default 2; `--prefetch` left at default
2) bounds the resident held-group staging buffer (`fwd_max_held_bytes`) directly, independent of K:

| seq | HBM savings (credits=1 vs credits=2) | Step-time cost |
|---|---|---|
| 8192 | negligible (below the >=32768 regime) | negligible |
| 16384 | negligible (below the >=32768 regime) | negligible |
| 32768 | **8-10%** | +/-2.3% |
| 65536 | **8-10%** | +/-2.3% |

This is the tuning axis to publish for application (3), replacing the old `--offload-tensors` 1/2/3 ask.

**Per-seqlen breakdown (credits=1, dataset of record, `job-20261011T171729Z`)** — backs the quick-reference headline's 3.80x/125.345→33.002s figure with the full sweep, not just the seq=65536 endpoint:

| seq | pin_speedup | pinned step_s | host D2H GiB/step | peak HBM reserved (GB) |
|---|---|---|---|---|
| 8192 | 3.08x | 5.76 | 55.4 | 54.30-54.49 |
| 16384 | 4.24x | 8.45 | 110.9 | 59.40-59.44 |
| 32768 | 4.36x | 14.94 | 221.8 | 75.48-75.54 |
| 65536 | 3.80x | 33.00 | 443.5 | 124.95-125.10 |

Pageable-arm step times aren't restated here (available in the job log); pin_speedup × pinned step_s reproduces them (e.g. 65536: 33.00 × 3.80 ≈ 125.3s, matching the headline's 125.345s).

**Seq8192/16384/32768/65536 capability result — stop at seq64k (explicit decision).** The widened-scope,
`--offload-tensors -1` sweep passes cleanly at seq 8192, 16384, 32768, and 65536 (seq>=32768 via calibrated
discovery above). Decision: do not push the capability sweep past seq 65536 for this publish — seq64k is
sufficient to demonstrate the capability story (credit-bounded saved-activation offload scaling to long
context) without spending further GPU time chasing a higher ceiling that isn't needed for the publish bar.

Repro commands, environment setup (H200 torch 2.14 + flash-attn 2.8.3 C++20 rebuild), and the matched
ckpt-activation comparison baseline are in `saved_activation_offload/README.md`.
