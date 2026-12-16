<!--
EDITOR NOTES (not rendered). Short blog, 2026-11-13. There is no long report (dropped 2026-11-14): the how (flags per framework,
setup, method, reproduction commands) lives in the DeepSpeedExamples benchmarks/cpu_offload README. Table values
are in the hidden source comments below. Headings follow the blog layout in LAYOUT.md.

Blocks publish:
- Intel Arc Pro B60: every result (single and multi-device) is not collected.
- Ascend 910B: results are in PR #2 (sfc-gh-truwase/DeepSpeed), under review. The device-to-node discovery is done: no per-die
  NUMA mapping is exposed; ascend-dmi --info --detail reports CPU Affinity 0-39 for every NPU die (uniform, not per-die).
  An 8-device × 8-node pinned-copy matrix found no device-specific node preference. The runs bind node 0 (single device) and node = rank on NPU dies 8-15 (eight NPU dies, both dies of NPU 4-7) by convention; the Methodology table
  and source comment record this.
- Binding rule (user, 2026-12-01; replaces the 2026-11-13 launcher-only rule): each machine is bound the way its users
  would have to, as listed in the Methodology table. Use the launcher's own binding where the accelerator reports its
  NUMA node and the launcher's placement matches it; otherwise bind each rank explicitly to its accelerator's node.
- Ascend 910B pin backend: depends on DeepSpeed PR #9317 (https://github.com/deepspeedai/DeepSpeed/pull/9317). The Ascend 910B rows cannot publish until it lands.
- Figures (media/) and the contributor list.
- Benchmark links currently point to the VenusTZZ/DeepSpeedExamples fork branch pin-memory-experiments-npu; switch them to upstream deepspeedai/DeepSpeedExamples at publication.

Collected:
- Ascend 910B (64 GB HBM per die, CANN 9.1.0, driver 26.1.1): single-device rows collected 2026-12-07 on device 15,
  3 reps, 10 timed steps + 1 warmup; the device reports no NUMA node, so the rows bind node 0's
  cores and memory (0-39). Model-tensor at seq 6144 for Qwen3-4B (1.309x; 3 reps; 3.860→2.938 s; peak 47.08 GB;
  no-offload 6144 OOM; collected 2026-12-07 on device 15) and seq 4096 for Qwen3.5-4B
  (1.301x; 3 reps; 3.943→3.039 s; peak 41.56 GB; no-offload 4096 OOM; collected 2026-12-07 on device 15); activation checkpoint at 128K packed 4K for Qwen3-4B and 72K dense for Qwen3.5-4B
  (1.02x / 1.01x; 3 reps; 36.525→35.770 s / 38.481→38.021 s; above the no-offload walls; collected 2026-12-07 on device 15; Qwen3.5 is dense because the NPU packed path lacks a causal_conv1d that honors seq_idx, and the packed probe is numerics_valid=false; H200 uses packed 4K with causal-conv1d); saved-activation offload at 12K for both models,
  3 reps, launcher-bound, collected 2026-12-07 on device 15: Qwen3-4B 1.21x (7.034→5.814 s) and
  Qwen3.5-4B 1.19x (8.514→7.133 s). Multi-device tables collected 2026-12-08 on dies 8-15, 3 reps;
  all-NPU copy bandwidth is collected on eight NPU dies.
-->

# Efficient CPU Offload: Pinned Memory, NUMA Placement, and CPU Threads

## Introduction

CPU offload is an important technique for scaling training. By keeping model state or activations in host memory instead of accelerator memory, it reduces the accelerator memory a job needs, so a smaller or cheaper accelerator can train a model that would not otherwise fit, or a given accelerator can take on longer sequences. Its performance depends on efficient data transfers between accelerator and host memory, and on the host work around them. Three host-side settings control both: **pinning** the host buffers, **NUMA placement** of host memory and threads, and the number of **CPU threads** for host compute such as a CPU optimizer. Pinned host memory is locked in place and registered with the accelerator, so the accelerator can copy it directly; NUMA placement keeps a process's threads and host memory on the CPU socket nearest its accelerator.

This blog shows:

1. The performance impact of tuning these settings on four workloads (three offload training workloads and host-device copies), across three accelerator types, on single-device and multi-device runs.
2. How PyTorch-ecosystem frameworks support pinning, NUMA placement, and CPU threads.
3. Best practices.

The [benchmark README](https://github.com/VenusTZZ/DeepSpeedExamples/tree/pin-memory-experiments-npu/benchmarks/cpu_offload) in DeepSpeedExamples has the setup, the method, the settings for each framework, and the commands to reproduce every result.

## Performance impact of tuning

### Workloads and hardware

We evaluated four workloads and measured how much faster each runs when the settings are tuned, starting with pinned versus pageable host memory. The first three are offload training workloads, which can be combined in one job; every training run used DeepSpeed. The last measures the copies themselves:

- **Model-tensor offload.** Parameters and optimizer states live in host memory and are copied to the accelerator as needed (DeepSpeed ZeRO CPU offload). The multi-device runs offload only the optimizer and keep the parameters on the accelerator.
- **Activation checkpoint offload.** The inputs saved by activation checkpointing go to host memory in the forward pass and come back for recomputation (DeepSpeed CPU checkpointing).
- **Saved-activation offload.** Every tensor saved for the backward pass inside each decoder layer goes to host memory and comes back, with no recomputation. This one is a DeepSpeedExamples recipe built on DeepSpeed's pinned memory, accelerator APIs, and ZeRO engine; the offload logic itself lives in the recipe, not in DeepSpeed.
- **Host-device copies.** A microbenchmark that copies 256 MiB host buffers to the accelerator and back, the transfer every offload workload depends on.

On a single accelerator, the two activation workloads also offload the optimizer, and pinning covers its host buffers too. The multi-device activation runs keep the optimizer on the accelerator.

We ran every workload on three accelerator types; the training workloads used two Hugging Face model families:

| Accelerator | Qwen3 (dense) | Qwen3.5 (hybrid linear and full attention) |
|-------------|---------------|--------------------------------------------|
| NVIDIA H200 | 8B; 32B for multi-device optimizer offload | 9B; 27B for multi-device optimizer offload |
| Huawei Ascend 910B | 4B; 14B for multi-device optimizer offload | 4B; 9B for multi-device optimizer offload |
| Intel Arc Pro B60 | *pending* | *pending* |

<!-- TODO: B60 model sizes once collected (BLOG_PLAN.md: Qwen3-0.6B or 1.7B, Qwen3.5-0.8B or 2B, by host RAM). -->

### Methodology

Every run is on a single host (multi-node runs were not tested), with randomly initialized models in bf16 at batch size 1. We picked a model size or sequence length that needs offload for stable training: without it, training either runs out of accelerator memory or runs so close to the limit that a small change can push it over. Model size and sequence length differ by machine, so compare results within a column, not across columns. <!-- Fit evidence (H200, ARXIV_DRAFT.md at 3d2fd3b). Saved-activation lengths are measured against training without checkpointing, its no-recomputation counterpart; plain checkpointing still fits them. single-device checkpoint offload 256K: plain checkpointing runs out of device memory on Qwen3.5-9B and fits Qwen3-8B with 3.7 GB to spare. Single-device saved-activation 64K: offloaded activations are about 7.3 MB per token per rank (about 480 GB at 64K), far beyond 141 GB, so no-offload training cannot fit (arithmetic, not a measured wall). Single-device model-tensor 4K: Qwen3-8B with AdamW on the GPU needs about 128 GB for weights, gradients, and optimizer state before activations (arithmetic, not measured). 8xH200 optimizer offload 4K: GPU AdamW does not fit Qwen3-32B and fits Qwen3.5-27B with about 14.5 GB to spare. 8xH200 checkpoint offload 256K per GPU: past the checkpointing-only walls (233,472 and 208,896 tokens per GPU). 8xH200 saved-activation 16K per GPU: past the no-checkpointing walls (14,336 and 10,240). On the Ascend 910B 64 GB dies, the 12K saved-activation row is above the measured no-offload wall: Qwen3-4B passes at 7K and OOMs at 8K, and Qwen3.5-4B passes at 5K and OOMs at 6K, so 12K cannot fit; the 7.3 MB per token per rank arithmetic agrees (about 87 GB). Ascend and B60 lengths should follow the same rule. --> The benchmark README lists hardware and software versions.

Machines differ in what they tell a launcher about placement, so we bound each one the way its users would have to:

| | H200 | Ascend 910B | Arc Pro B60 |
|---|---|---|---|
| Host CPU | 2× Intel Xeon 8488C, 2 NUMA nodes | Huawei Kunpeng 920, 8 NUMA nodes (Atlas 900 A3 SuperPoD Compute Node with Lingqu/UnifiedBus host fabric) | *pending* |
| Accelerators in the host (used) | 8 (8) | 16 NPU dies (8 used) | *pending* |
| Accelerator reports its NUMA node | Yes | No per-die (all NPU dies report 0-39) | *pending* |
| How each rank was bound | DeepSpeed's launcher | By convention, because no per-die mapping is exposed (the official `ascend-dmi` affinity is 0-39 for every NPU die): node 0 for the single device; rank i → node i for the eight NPU dies. DeepSpeed's launcher with `--include` follows the same convention. | *pending* |

Each speedup compares pageable and pinned memory under the same binding, with each process's cores and memory on one NUMA node: the accelerator's node where it reports one (H200), and the rank's assigned node by convention on the Ascend. On the H200, each GPU reports its node, and DeepSpeed's launcher assigns ranks to cores in rank order, so we used its binding. The Ascend NPUs report no per-die node, so the single device binds node 0 and rank i binds node i on the eight dies to spread pinned host memory; node 0 is a fixed reference, not a device-to-node mapping. An 8-device × 8-node pinned-copy matrix found no device-specific node preference (max/min ratio 1.031–1.044 H2D, 1.020–1.034 D2H), and the earlier 26% remote-node penalty was a historical 910B4 measurement not reproduced on the 910B. DeepSpeed's launcher matched per-rank numactl given `--include`: within 0.12% at the published optimizer shapes; torchrun's `--numa-binding=node` is unavailable on this torch build. The framework comparison below uses the H200 for cross-framework claims and the Ascend for launcher-versus-numactl. On the Ascend 910B, the pinned measurements use the NPU pin backend (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`) implemented in [DeepSpeed PR #9317](https://github.com/deepspeedai/DeepSpeed/pull/9317).

<!-- Sources: H200 host (EXPERIMENTS_HANDOFF.md huge-pages setup): 192 CPUs, GPU0-3 on node 0, GPU4-7 on node 1. Ascend 910B host (PR #2): Atlas 900 A3 SuperPoD Compute Node with Lingqu/UnifiedBus host fabric, 8 NPU boards x 2 dies = 16 NPU dies, 64 GB HBM per die, 320 CPUs; PCI ID `0xd803` (see EXPERIMENTS_HANDOFF hardware identification). Ascend device-to-node mapping: no per-die mapping is exposed; ascend-dmi --info --detail reports CPU Affinity 0-39 for all 16 NPU dies (identical for every die; unchanged when the querying process is pinned to 40-79), so the single device binds node 0 and eight-die rank i binds node i as a memory-spreading convention; devices 8-15 are both dies of NPU 4-7. The 910B4 historical row is a separate machine, so its 25.97 GB/s does not bound the 910B. B60 host. A 2026-12-14 pinned-copy matrix on 910B (devices 8-15 × nodes 0-7, 256 MiB native-registered, warmup 5, iters 30, 3 reps; extra devices 0 and 1 matched) found no per-device node preference: all devices best node 2 H2D / node 3 D2H; max/min 1.031-1.044 H2D and 1.020-1.034 D2H; device 15 node 0 vs 7 117.14/112.77 H2D and 44.64/44.79 D2H GB/s. The 26% remote penalty came from 910B4, not 910B. -->


### Single device: pinning speedup

<!-- FIGURE: media/single_device.png — pin speedup per workload, one panel per machine, Qwen3 and Qwen3.5 as separate bars. -->

| Workload | Model | H200 (Tokens) | Ascend 910B (Tokens) | Arc Pro B60 (Tokens) |
|----------|-------|---------------|-----------------------|----------------------|
| Model-tensor offload | Qwen3 | **2.73×** (4K) | **1.31×** (6K) | *pending* |
| | Qwen3.5 | **2.78×** (4K) | **1.30×** (4K) | *pending* |
| Activation checkpoint offload | Qwen3 | **1.15×** (256K) | **1.02×** (128K) | *pending* |
| | Qwen3.5 | **1.15×** (256K) | **1.01×** (72K) | *pending* |
| Saved-activation offload | Qwen3 | **2.74×** (64K) | **1.21×** (12K) | *pending* |
| | Qwen3.5 | **3.79×** (64K) | **1.19×** (12K) | *pending* |

Speedup is the pageable step time divided by the pinned step time, with both runs bound as described in the methodology, the fairest pageable baseline we found. On the H200, the 256K checkpoint-offload steps pack 4K-token samples, while saved-activation offload trains one 64K-token sequence. torchrun's binding covers CPU cores only, so it left H200 pageable steps up to 1.6× slower; its pin ratios ran 1.31× to 5.94×, against 1.15× to 3.79× with memory bound as well, overstating what pinning adds to a well-placed job. Pinning helped every training workload on the H200; on the Ascend 910B it helped model-tensor and saved-activation offload and made no measurable difference on the activation rows. The gain tracks how much of the step is copying: on the H200, model-tensor and saved-activation offload move the most data and gain the most, while checkpoint offload copies one tensor per layer and gains least. Qwen3.5 saved-activation offload gains most of all, plausibly because its linear-attention layers add compute only linearly with sequence length, so copies stay most of the step. The Qwen3.5 activation checkpoint rows are dense on the Ascend 910B and packed 4K-token samples on the H200; the Qwen3 rows pack 4K-token samples on both machines.

### Multiple devices: pinning, NUMA placement, and CPU threads

With several ranks on one host, the ranks share host memory, sockets, and cores, so placement and threads start to matter alongside pinning. The tables below start from an untuned launch (ranks unbound, memory pageable even though DeepSpeed pins by default, one OpenMP thread per rank), on 8×H200 and 8 Ascend NPU dies. Each number is the untuned step time divided by the step time with the named setting changed; **All** changes every setting that applies to the workload. NUMA binding and **All** use each machine's binding from the methodology, except where noted below.

<!-- FIGURE: media/levers.png — speedup from the untuned launch for each setting alone and all together, one group per workload, one panel per machine. -->

**Qwen3, 8×H200**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3-32B, 4K tokens per GPU | 1.68× | 0.89× (cores only) | 1.51× | **2.97×** |
| Activation checkpoint offload, Qwen3-8B, 256K tokens per GPU | 1.24× | 1.13× | — | **1.24×** |
| Saved-activation offload, Qwen3-8B, 16K tokens per GPU | 5.98× | 2.49× | — | **6.29×** |

**Qwen3.5, 8×H200**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3.5-27B, 4K tokens per GPU | 1.62× | 1.07× (cores only) | 1.55× | **2.86×** |
| Activation checkpoint offload, Qwen3.5-9B, 256K tokens per GPU | 1.22× | 1.12× | — | **1.22×** |
| Saved-activation offload, Qwen3.5-9B, 16K tokens per GPU | 5.79× | 2.78× | — | **7.14×** |

**Qwen3, 8 Ascend NPU dies**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3-14B, 8K tokens per NPU | 1.11× | 1.02× | 1.58× | **1.81×** |
| Activation checkpoint offload, Qwen3-4B, 76K tokens per NPU | 1.02× | 1.01× | — | **1.02×** |
| Saved-activation offload, Qwen3-4B, 8K tokens per NPU | 1.16× | 1.21× | — | **1.58×** |

**Qwen3.5, 8 Ascend NPU dies**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3.5-9B, 24K tokens per NPU | 1.05× | 1.02× | 1.22× | **1.28×** |
| Activation checkpoint offload, Qwen3.5-4B, 64K tokens per NPU | 1.01× | 1.00× | — | **1.01×** |
| Saved-activation offload, Qwen3.5-4B, 8K tokens per NPU | 1.34× | 1.25× | — | **1.57×** |

*Ascend 910B rows: 8 NPU dies (Phy-ID 8-15), 10 timed steps + 1 warmup (5 for saved-activation). All rows are medians of three runs; ratios use the untuned launch as the numerator; CPU threads is 40 unbound pageable threads on the optimizer row. The **All** column is bold.*

On the Ascend 910B host, CPU threads are the largest lever for optimizer offload (1.22× at 9B 24K and 1.58× at 14B 8K); pinning still adds 1.05–1.11×, and the full combination reaches 1.28–1.81×. Activation checkpoint offload stays around 1.00–1.02×. On saved-activation, pinning alone gives 1.16× on Qwen3 and 1.34× on Qwen3.5; in the three-run set, the bound NUMA and All step times reproduce to within 1–2%; combining pinning with binding reaches 1.57–1.58×. On eight NPU dies the copy path is 5.2× faster host-to-device and 3.5× device-to-host; the end-to-end ratios are smaller because only part of each step copies.

*Arc Pro B60 multi-device training results: pending.* <!-- TODO: Arc Pro B60 multi-device training table. -->

<!-- Sources, Ascend 8-device, 2026-12-08, dies 8-15, 10 timed steps + 1 warmup (5 for saved). All ratios use the untuned unbound pageable one-thread launch. Optimizer rows are medians of three runs: Qwen3-14B 8K untuned 16.497/16.146/16.192 s, pinned 14.509/14.490/14.668 (1.114x), bound 15.714/15.780/15.833 (1.023x), 40 threads 10.883/10.243/10.144 (1.576x), All 8.959/8.942/8.948 (1.810x); Qwen3.5-9B 24K untuned 20.782/20.631/20.336 s, pinned 19.854/19.497/19.792 (1.047x), bound 20.218/20.284/20.196 (1.017x), 40 threads 16.979/16.930/16.801 (1.219x), All 16.079/16.077/16.091 (1.283x). Activation rows are medians of three runs: Qwen3-4B 76K ds_async packed 4K untuned 24.638/24.708/24.650 s, pinned 24.196/24.257/24.217 (1.018x), bound 24.500/24.524/24.479 (1.007x), All 24.259/24.160/24.296 (1.016x), res 57.80; Qwen3.5-4B 64K ds_async dense untuned 31.492/31.497/31.534 s, pinned 31.143/31.144/31.142 (1.011x), bound 31.379/31.387/31.389 (1.004x), All 31.141/31.137/31.140 (1.012x), res 59.73. Saved rows are medians of three per-run ratios; in the original three-run set, bound NUMA/All step times reproduce within 1-2%. Qwen3-4B 8K three runs: untuned 4.272/4.431/4.781 s, pinned 3.571/4.045/4.108 s (ratios 1.197/1.095/1.164, median 1.164), bound 3.646/3.661/3.661 (median 1.210), All 2.801/2.811/2.835 (median 1.576); Qwen3.5-4B 8K: untuned 5.654/5.353/5.817 s, pinned 3.803/4.674/4.334 (ratios 1.487/1.145/1.342, median 1.342), bound 4.520/4.520/4.517 (median 1.251), All 3.605/3.608/3.605 (median 1.568). No-offload OOM: 14B 8K (tried 3.46 GiB, free 1.99), 9B 24K (tried 11.37 GiB, free 10.50), activation 76K (tried 22.03 GiB logits) and 64K (tried 30.31 GiB logits), both saved 8K rows. Bound pageable -> bound pinned (the bound-ratio note for the Pinning column, which uses the untuned launch in the table): activation 1.01x/1.01x; saved-activation 1.30x (Qwen3) and 1.25x (Qwen3.5). The optimizer matrix has no bound pinned arm without the 40-thread change (All adds 40 threads), so the optimizer bound-to-bound ratio is not reported; the earlier 1.09x/1.04x mixed the bound pageable and unbound pinned arms. The earlier saved 1.02x/1.19x used the same mixed denominator, which does not close the table's NUMA x bound-pinning = All decomposition. Launchers and threads: published rows use DeepSpeed's launcher; OMP_NUM_THREADS is 1 except 40 in optimizer threads/All and activation All (saved-activation uses 1 in all arms); single-device training rows use DeepSpeed's launcher (OMP 40). Detail in EXPERIMENTS_HANDOFF Launcher and thread configuration. -->

<!-- Sources, optimizer offload: Pinning, NUMA binding, and All from job-20261113T151443Z, all against that job's untuned launch (torchrun unbound, one thread). Qwen3-32B untuned 28.83 s; pinned 17.18 s (1.68x); torchrun --numa-binding=node 32.52 s (0.89x); deepspeed --bind_cores_to_rank pageable 15.35 s (1.88x), pinned 9.71 s (2.97x). Qwen3.5-27B untuned 22.82 s; pinned 14.06 s (1.62x); torchrun binding 21.33 s (1.07x); DeepSpeed launcher pageable 12.61 s (1.81x), pinned 7.97 s (2.86x). CPU threads from job-20261111T024327Z (unbound, 12 threads, pageable): 30.16 -> 20.02 s (1.51x), 22.71 -> 14.67 s (1.55x). Earlier drafts divided the Nov 11 untuned step by later launcher times (3.08x, 1.96x, 2.84x, 1.80x); replaced 2026-11-14. Activation checkpoint: job-20261112T192249Z. Saved-activation: job-20261110T223544Z. -->

Notes on the tables:

- A dash means the CPU-threads ablation is not reported: the activation and saved-activation rows keep the optimizer on the GPU and the benchmark has no host optimizer to thread. The **All** arm still uses the thread setting of that launch where one was set: OMP_NUM_THREADS=40 for activation **All** and 1 for saved-activation in every arm.
- On the H200, DeepSpeed's launcher always sets threads along with binding, so for optimizer offload the NUMA binding column uses torchrun's core-only binding with one thread. It did not help (0.89× and 1.07×), because torchrun binds cores but not memory. For optimizer offload on the Ascend 910B, the NUMA binding column uses DeepSpeed's launcher (`--bind_cores_to_rank`, which binds rank N to cores 40N-40N+39 and memory node N because the NPUs report no NUMA node); it helped slightly (1.02x on both optimizer rows). This column is an ablation that isolates NUMA binding; the published **All** column also uses DeepSpeed's launcher. Across the Ascend tables, OMP_NUM_THREADS is 1 except in the optimizer CPU-threads and All arms and the activation All arm, which use 40; saved-activation uses 1 in every arm (its bound arms use a small wrapper to reset the launcher's default 40 to 1). In a separate parity check, DeepSpeed's launcher matched the per-rank numactl reference at the published optimizer shapes (within 0.12%) and on the pinned saved-activation cells (0.1–0.8%), with OMP_NUM_THREADS matched (the saved OMP=1 launcher arm used a wrapper to override the launcher's default of 40). torchrun's `--numa-binding=node` is unavailable on this torch build: it calls the CUDA-only device-properties API and raises `Torch not compiled with CUDA enabled`.
- On the H200, with pinning off, DeepSpeed's binding and threads together gave 1.88× on Qwen3-32B and 1.81× on Qwen3.5-27B; with pinning on, that launch is the **All** column.
- On the H200, the optimizer-offload CPU threads column comes from an earlier job, against the untuned launch in that job.
- On the H200, the checkpoint-offload rows pack 4K-token samples into each step; the saved-activation rows train one 16K-token sequence per GPU. On the Ascend 910B, the activation rows use 76K tokens per NPU for Qwen3 and 64K for Qwen3.5; the saved-activation rows train one 8K-token sequence per NPU.

On the H200, because the starting point is unbound and pageable, the Pinning column also recovers some of the slowdown that binding fixes. Against a pageable run bound by DeepSpeed's launcher, pinning alone was 1.10× for Qwen3-8B checkpoint offload and 2.53× (Qwen3-8B) and 2.57× (Qwen3.5-9B) for saved-activation offload.

Offload is also what makes these runs fit. With the optimizer on the GPU, checkpoint offload fit 2.25× as many tokens per GPU as plain checkpointing on Qwen3-8B, and at least 1.98× as many on Qwen3.5-9B. Saved-activation offload fit 2.29× (Qwen3-8B) and 2.40× (Qwen3.5-9B) as many tokens as training without checkpointing, but still far fewer than checkpointing, so for long sequences on this machine checkpointing remains the better choice over saved-activation offload.

### Host-device copies

The step-time gains come from faster copies. The table gives the pinned speedup for 256 MiB copies in each direction, per device, bound to the node assigned to each device (the accelerator's node where it reports one), with one device copying and with all eight devices used in these runs copying at once (the Ascend node has 16 NPU dies but these runs use 8 dies; both hosts are bound by DeepSpeed's launcher).

<!-- FIGURE: media/h2d_d2h.png — pinned speedup per direction, one panel per machine, one device and all devices copying. -->

| Machine | Direction | One accelerator copying | All accelerators copying |
|---------|-----------|--------------------|---------------------|
| H200 | Host to device | **5.3×** | **3.3×** |
| H200 | Device to host | **3.1×** | **1.7×** |
| Ascend 910B | Host to device | **4.2×** | **5.2×** |
| Ascend 910B | Device to host | **1.6×** | **3.5×** |
| Arc Pro B60 | Host to device | *pending* | *pending* |
| Arc Pro B60 | Device to host | *pending* | *pending* |

<!-- Sources: H200 one device under deepspeed --bind_cores_to_rank --bind_core_list=0-47: 10.36 -> 55.40 (H2D), 17.59 -> 54.95 (D2H) GB/s (job-20261113T215205Z, median of 3); all eight: 8.57 -> 27.91, 15.00 -> 26.18 GB/s per GPU (job-20261113T151443Z). Ascend 910B (4 KiB host pages for both arms; native = Ascend NPU pin backend (aclrtMallocHost + ACL_HOST_REG_MAPPED; DeepSpeed PR #9317, https://github.com/deepspeedai/DeepSpeed/pull/9317); controlled method: random buffers SEED=0, 800 pageable / 4000 native-pin iterations, 20 warmup, event+wall timing, actual buffers verified in both directions, 3 fresh-process reps, GB/s = bytes*iters/s/1e9): single pageable 28.31/27.97, native 117.49/44.60 GB/s (H2D/D2H, median of 3); eight pageable 11.39/11.30, native 59.50/39.39 GB/s per die (median of 3, synchronized across ranks). Native/pageable: 4.2x/1.6x single, 5.2x/3.5x eight. The 2 MiB random-buffer checks (same controlled method, 3 reps, 2026-12-15; constant-buffer 2026-12-11 record archived) measured pageable 59.69/43.16 single and 39.77/37.27 eight (native 117.53/44.60 single and 59.72/39.39 per die), but the native-pinned buffer is a 4 KiB allocator, so those are recorded as a page-size sensitivity, not a pin speedup. The 100+ GB/s native rate uses the Ascend NPU pin backend (aclrtMallocHost + ACL_HOST_REG_MAPPED), still through DeepSpeed's pin interface; the single- and multi-device training rows use the same interface. Binding: single-device and eight-die copy runs use DeepSpeed's launcher (single: --include localhost:15 --bind_cores_to_rank --bind_core_list=0-39; eight: --include=localhost:8,9,10,11,12,13,14,15 --bind_cores_to_rank --no_local_rank). Host-link context and copy-path evidence: the host identifies as an Atlas 900 A3 SuperPoD Compute Node (dmidecode): 8 NPU boards x 2 dies = 16 NPU dies (64 GB HBM each), 4 Kunpeng 920 7285Z CPUs (320 cores). CANN reports SoC_version=Ascend910_9392 (Short_SoC_version=Ascend910_93); the host configuration is consistent with the dual-die Ascend 910C compute-node architecture described by Zuo et al. (arXiv:2506.12708v2). The CPU and each NPU die are connected by the L1 Lingqu/UnifiedBus host fabric (not PCIe; the lspci/ascend-dmi PCIe x1 Gen1 entry is the management link). Zuo et al. Table 1 reports per-die, unidirectional, intra-node NPU-CPU read/write bandwidths of 151/110 GB/s (inter-node 147/107; table note: NPU-related metrics are per-die, each Ascend 910C has two dies). arXiv:2612.05370 §5.1 cites these values from Zuo et al. and measures NPU-NPU only. Table 1 does not state its measurement configuration (API/copy path, host allocation or registration, buffer size, number of dies/streams); we cite 151/110 as architectural context only, not as a utilization baseline. Same-host copy-path cross-check at 256 MiB on die 15 (4 KiB host pages, random data): Huawei ascend-dmi --bw 7.2.RC1 61.50/44.74 GB/s (stable over 64 MiB-1 GiB: H2D 61.2-61.7, D2H 44.74-44.78); default torch pin_memory() 60.79/44.18 GB/s; torch with PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True 116.87/44.20 GB/s (in torch_npu CachingHostAllocator.cpp, pin_memory() calls ACL_HOST_REG_MAPPED only under pinned_mem_register=True; the DeepSpeed native pin path does aclrtMallocHost + npuHostRegister(ACL_HOST_REG_MAPPED), PR #9317); DeepSpeed native pin 117.49/44.60 GB/s (3 verified reps); PR #9317 retest 116.45/44.19 GB/s. Enabling MAPPED registration raises H2D by about 92% while D2H changes by less than 0.1%, moving the H2D/D2H ratio from about 1.38x to about 2.64x; the 117.5 GB/s H2D is below the 151 GB/s per-die NPU-CPU read bandwidth reported in Table 1. msprof on the DeepSpeed path shows one 256 MiB H2D MEMCPY_ASYNC task taking about 2.3 ms (116.7 GB/s) and four contiguous D2H tasks totaling about 6.1 ms (44.0 GB/s), consistent with wall-clock timing; 1/2/4 streams give D2H aggregate 44.12/43.65/43.51 GB/s, suggesting a sustained copy-path limit of approximately 44 GB/s under the tested conditions. The underlying reason the tested ACL D2H path sustains about 44 GB/s remains open; we do not attribute the H2D/D2H difference to asymmetric fabric read/write bandwidth. End-to-end sanity check: saved-activation offload at 12K moves 95.38 GB/step selected tensors for Qwen3-4B (5.814 s pinned step) and 88.97 GB/step for Qwen3.5-4B (7.133 s pinned step), implying average transfer rates of about 16.4 and 12.5 GB/s per direction; these averages include computation and are consistent with the measured copy bandwidths, but do not independently establish peak throughput. The 4.2x/5.2x H2D speedups are pinned-vs-pageable measurements on this copy path and are scoped to the tested MAPPED-registered path. The earlier 4K table (single pageable 19.04/18.76, native 42.56/42.17; eight pageable 9.17/10.85, native 40.04/38.94) mixed a 4K pageable run on chip 15 with a legacy-mlock native run on chip 7 and earlier constant/unwritten-buffer checks; those archived numbers are superseded by the controlled same-page, random-buffer, initialized and verified rows above and should not be trusted or compared with them. -->

Only part of a step is copying: on one H200, host-to-device copies were 5.3× faster and device-to-host copies 3.1× faster, while training steps were 1.15× to 3.79× faster. On the Ascend 910B, the copy-path speedup is 4.2× host-to-device and 1.6× device-to-host with one device, and 5.2×/3.5× with eight: with eight NPU dies, per-die pageable H2D falls by about 60% while pinned falls by about 49%, and pageable D2H falls by about 60% while pinned falls by only about 12%. The Ascend rows use 4 KiB host pages and random-buffer data; in the 2 MiB random-buffer checks, the pageable arm alone copied about 2.1× faster host-to-device than at 4 KiB (3.5× with eight). With all eight H200 GPUs copying, pinned bandwidth per GPU halves while pageable bandwidth falls only 15–17%, so the speedup shrinks; the halving is consistent with GPU pairs sharing PCIe switch uplinks on our server, though a cap on total host bandwidth would look the same; pageable copies are limited by CPU staging rather than the link. Pinned copies in eight-GPU training ran at the same ceiling as this benchmark. Placement also starts to reach pinned copies: with all eight GPUs copying, unbound pinned device-to-host copies were 19% slower than under either launcher's binding, while with one GPU they were unchanged.

### What the results show

- **Pinning is the biggest single lever when the step is copy-bound.** From an untuned start, it alone made 8-GPU Qwen3-8B saved-activation offload 5.98× faster, against 2.49× for NUMA binding alone. Against a bound pageable run it was still 2.53×.
- **When the CPU computes, threads matter as much as pinning.** With the optimizer offloaded, CPU Adam is host compute that pinning cannot speed up. On 8-GPU Qwen3-32B, giving it 12 threads per rank was worth 1.51×, close to pinning's 1.68×, and all three settings together gave 2.97×. The settings interact: a pinned step with one thread was still slower than a pageable step with binding and threads.
- **Pinning makes placement matter less, not zero.** On 8×H200, binding moved the pageable step by up to 2.8×, a gain binding cores alone did not capture. The pinned step moved by about 5% or less, except on Qwen3.5: 23% for saved-activation offload and 11% for optimizer offload with 12 threads; binding cores alone closed both. An unbound comparison can overstate the benefit of pinning by up to 2.4×.
- **Contention caps multi-device pinned copies.** With all eight H200 GPUs copying at once, the per-GPU pin advantage shrank from 5.3× to 3.3× host to device.
- **Registration, not page-locking, makes host memory fast on the H200.** Memory that was locked but not registered with the device driver copied at pageable speed.
- **Some settings did not help on the H200; huge pages are machine-dependent.** On the H200, huge pages changed step time by at most 4% once placement was fixed, and the two pinning backends tied once memory was registered. On the Ascend, 2 MiB pages raised pageable copy bandwidth; we did not test them end to end.

<!-- Ascend huge-pages sweep (earlier 4K-dense shapes, not the current single-device rows): 2 MiB pages shorten the pageable arm but do not close the model-tensor pin gap; the sweep did not cover the current Qwen3.5 4K row. The saved-activation 2 MiB arm covered only 0.812 of the range, below our 0.90 gate, so it was not adopted. See EXPERIMENTS_HANDOFF.md §2 item 12. -->

## Framework support in the PyTorch ecosystem

We compared four PyTorch training frameworks: PyTorch itself (including FSDP), Hugging Face Transformers and Accelerate, Megatron-LM with Transformer Engine, and DeepSpeed. Among them, DeepSpeed is the only one whose launcher binds each rank's memory as well as its cores and sets the rank's threads to match.

| Framework | Pinning | NUMA placement | CPU threads per rank |
|-----------|---------|----------------|----------------------|
| **DeepSpeed** | **On by default, adjustable per offloaded buffer** | **Launcher option binds each rank's cores and memory** | **Same option matches threads to each rank's cores** |
| PyTorch, including FSDP | Through PyTorch's allocator; on by default for FSDP offload | Binds cores only, not memory | One by default; set by the user |
| Hugging Face Transformers and Accelerate | Through PyTorch's allocator; offload is delegated to DeepSpeed or FSDP | Binds cores near each GPU, not memory | One by default on GPUs; set by the user |
| Megatron-LM, with Transformer Engine | Through PyTorch's allocator; on by default for offload | Left to the user | Left to the user |

<!-- Sources and the exact flags per framework: ARXIV_DRAFT.md at 3d2fd3b ("Across the PyTorch ecosystem"). DeepSpeed defaults verified in deepspeed/runtime/zero/offload_config.py, runtime/activation_checkpointing/offload_activations.py, launcher/launch.py, and utils/numa.py. The Accelerate and Megatron-LM rows are what the frameworks offer, read from their code; their binding was not timed (user, 2026-12-01), so make no performance claim for them. Accelerate's CPU affinity runs only on CUDA and only when an Accelerator or PartialState is created (accelerate/utils/environment.py). -->

In short, DeepSpeed covers all three settings with the least setup: pinning is on by default, and one launcher option binds each rank's cores and memory and sets its threads to match. Elsewhere, users reach the same settings only by configuring them separately; torchrun, for example, leaves a CPU optimizer on one thread per rank unless the user changes it.

<!-- Evidence (8xH200, ARXIV_DRAFT.md at 3d2fd3b, job-20261113T151443Z): with memory pinned and OMP_NUM_THREADS set by hand, torchrun --numa-binding=node ties deepspeed --bind_cores_to_rank on every workload (within 1%), so the blog claims ease of use, not speed. At torchrun's default one thread, pinned optimizer offload was 17.73 s vs 9.78 s (Qwen3-32B). -->

Can launcher binding replace binding each process by hand with a low-level tool such as numactl? On the H200, DeepSpeed's launcher matched it within 3% of step time on every training workload, single and multi-device. On the Ascend 910B it matched the per-rank numactl runs given the visible device list via `--include`: at the published optimizer shapes (Qwen3-14B 8K and Qwen3.5-9B 24K, three runs each) the gap is within 0.12%; on saved-activation the launcher-vs-numactl cells are within about 3% at OMP 1 (per-rank numactl vs DeepSpeed launcher: pageable 3.702 vs 3.755 s and 4.661 vs 4.519 s; pinned 2.895 vs 2.897 s and 3.677 vs 3.705 s; three runs, 2026-12-15) and within about 0.6% in the OMP 40 diagnostic matrix (DeepSpeed launcher vs numactl: pageable 3.677 vs 3.693 s and 4.662 vs 4.632 s; pinned 2.808 vs 2.816 s and 3.600 vs 3.618 s). In the saved-activation launcher arm at OMP_NUM_THREADS=1, a small wrapper set OMP_NUM_THREADS=1 before the bench started, overriding the launcher's default of 40 with binding while keeping the launcher's placement; a runtime probe records the per-rank thread count in the experiment record. torchrun's `--numa-binding=node` is unavailable on this torch build. On the H200, torchrun's binding matched numactl on pinned steps once the thread count was set to match. Some gaps remain, and we see them as areas for the frameworks to improve:

- **DeepSpeed's launcher** assigns cores by rank order, not by each accelerator's location, so it binds correctly only when that order lines up with the accelerators' NUMA nodes, as on our H200 host. Its memory binding is strict, so a rank cannot spill to the other node when its own fills up. On a multi-socket host, a single process binds memory only when told which cores to use.
- **torchrun** binds cores but not memory, which leaves pageable training steps slow, and it does not set threads to match the binding.
- **Accelerators that do not report their NUMA node**, such as the Ascend NPUs on our host, leave every launcher without the information it needs to place a rank by its accelerator. DeepSpeed's launcher still matched the per-rank numactl runs there when given the visible device list via `--include`: within 0.12% at the published optimizer shapes and within about 3% on the saved-activation cells (within about 0.6% in the OMP 40 diagnostic matrix), following the rank-order convention; torchrun could not bind at all on this torch build. A launcher option that takes each accelerator's node from the user would close this gap.

<!-- Evidence: ARXIV_DRAFT.md at 3d2fd3b. Single H200 (job-20261113T215205Z), DeepSpeed launcher vs per-process numactl --cpunodebind --preferred, pageable -> pinned: model-tensor 10.55 -> 3.86 vs 10.36 -> 3.75 s; checkpoint 256K 52.07 -> 45.44 vs 52.04 -> 45.42 s; saved-activation 64K 90.81 -> 33.11 vs 89.91 -> 33.06 s. 8xH200: saved-activation pin 2.53x vs 2.56x (Qwen3-8B), 2.57x vs 2.55x (Qwen3.5-9B); optimizer offload 15.41 -> 9.78 vs 15.53 -> 9.73 s; copies within 0.4 GB/s. torchrun pageable lags (single H200 saved-activation 124.67 s vs 90.81 s), pinned ties. Gaps from deepspeed/utils/numa.py (cores by local rank; -m only when a rank's cores fit one node; no core list = all physical cores, so no -m with one process) and torch/numa/binding.py (numactl --physcpubind only). Because the launcher matches numactl, the numactl-bound H200 results the blog still cites (registration, huge pages, backend tie) carry over; a launcher rerun is not required. Ascend 8-die launcher parity (2026-12-09, dies 8-15; saved-activation pageable rerun 2026-12-15): optimizer Qwen3-4B pageable 1.949 vs 1.949 s, pinned 1.891 vs 1.891; Qwen3.5-4B 2.344 vs 2.345, 2.288 vs 2.287; saved-activation Qwen3-4B pageable 3.677 vs 3.693, pinned 2.808 vs 2.816; Qwen3.5-4B pageable 4.662 vs 4.632, pinned 3.600 vs 3.618 (DeepSpeed launcher vs per-rank numactl; every cell within about 0.6%). Rank N -> cores 40N-40N+39, OMP 40; unbound gets all 320. The launcher needs `--include=localhost:8,9,10,11,12,13,14,15`; `--num_gpus=8` ignores ASCEND_RT_VISIBLE_DEVICES and uses devices 0-7. torchrun --numa-binding=node is unavailable: its binding path calls the CUDA-only device-properties API and raises on this torch build. Official-setting check (2026-12-11 optimizer; saved-activation rerun 2026-12-15, dies 8-15, three runs; optimizer OMP 40, saved OMP 1; per-rank numactl vs DeepSpeed launcher): optimizer Qwen3-14B 8K pageable 9017.8 vs 9016.2 ms, pinned 8899.8 vs 8910.0; Qwen3.5-9B 24K pageable 16103.6 vs 16103.4, pinned 16024.5 vs 16025.0; saved Qwen3-4B 8K pageable 3.702 vs 3.755, pinned 2.895 vs 2.897; Qwen3.5-4B pageable 4.661 vs 4.519, pinned 3.677 vs 3.705. All saved launcher-vs-numactl cells are within about 3%, and the absolute values are within about 3% of the published bound-pageable rows (3.661 s / 4.520 s). The official-setting saved OMP=1 launcher arm used omp1_launcher_wrap.py to set OMP_NUM_THREADS=1 before the bench imported torch, overriding launch.py's default OMP=40 while retaining --bind_cores_to_rank; OMP_NUM_THREADS=1 was set on both arms. A 2026-12-14 CPU-only probe under the same launcher command records OMP_NUM_THREADS=1 and torch.get_num_threads()=1 for all eight ranks with the wrapper (without wrapper: 40/40), with cpus=40r-40r+39 and mems=0-7. -->

The [benchmark README](https://github.com/VenusTZZ/DeepSpeedExamples/tree/pin-memory-experiments-npu/benchmarks/cpu_offload) lists the flags and settings for each framework.

## Best practices

- **Keep pinning on.** It improved copy-bound workloads and showed no measurable regression on the others. Turn it off only when the job cannot lock enough host memory for its offloaded buffers. Pinning has an upfront cost: allocating a pinned buffer faults in and registers every page, so it pays off for buffers reused step after step, as offloaded buffers are. For a one-off transfer of a large buffer, that setup can outweigh the faster copy.
- **Bind each rank to its accelerator's NUMA node.** On the H200, with pinned memory and threads set, binding cores was enough. If pinning is not an option, use DeepSpeed's launcher with core binding turned on, which binds each rank's memory as well as its cores; binding cores alone is not enough for pageable memory. If your accelerator does not report its NUMA node, find the node each NPU die is attached to and bind each rank to it yourself. If the host topology exposes no node either, bind by convention (for example, rank i to node i), record the choice, and say so.
- **Give a CPU optimizer all the cores its rank owns.**
- **Measure on your own host, against a bound baseline.** Results do not transfer between machines.
- **Don't count on huge pages or a different pinning backend for speed.** On the H200, huge pages changed step time by at most 4%, and the two backends tied. On the Ascend, 2 MiB pages raised pageable copy bandwidth; we did not test them end to end.

## Conclusion

CPU offload buys capacity with host memory, and three host-side settings decide how much speed that capacity costs. Pinning is the biggest single lever when the step is dominated by copies: against a bound pageable baseline, it made DeepSpeed ZeRO CPU offload 2.73× to 2.78× faster on one H200, and our saved-activation offload recipe up to 3.79× faster on one H200 and 2.57× on eight. When the CPU computes, as with an offloaded optimizer, CPU threads matter as much, and the three settings together made an 8-GPU optimizer-offload step 2.86× to 2.97× faster than an untuned launch. Keep pinning on, bind each rank to its accelerator's NUMA node where the accelerator reports one (otherwise follow the documented convention), and give the CPU optimizer its cores.

As future work, we plan to extend this study to machines where the CPU and accelerator share a coherent chip-to-chip (C2C) link instead of PCIe, such as NVIDIA Grace Hopper and Grace Blackwell. There, the accelerator can access host memory over that link, including pageable memory, and accelerator memory can appear as its own NUMA node. Whether pinning, NUMA placement, and CPU threads play the same roles there is an open question.

The benchmarks, the settings for each framework, and the commands to reproduce every result are in [DeepSpeedExamples `benchmarks/cpu_offload`](https://github.com/VenusTZZ/DeepSpeedExamples/tree/pin-memory-experiments-npu/benchmarks/cpu_offload). <!-- TODO: switch to deepspeedai/DeepSpeedExamples master. -->

## Contributors

<!-- TODO: contributor list (DeepSpeed, Snowflake, Intel, Huawei Ascend). -->
