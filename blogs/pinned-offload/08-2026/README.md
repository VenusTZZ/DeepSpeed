<!--
EDITOR NOTES (not rendered). Short blog, 2026-11-13. There is no long report (dropped 2026-11-14): the how (flags per framework,
setup, method, reproduction commands) lives in the DeepSpeedExamples benchmarks/cpu_offload README. Table values
are in the hidden source comments below. Headings follow the blog layout in LAYOUT.md.

Blocks publish:
- Intel Arc Pro B60: every result (single and multi-device) is not collected.
- Ascend 910B3: results are in PR #2 (sfc-gh-truwase/DeepSpeed), under review. The card-to-node check is done: the NPU
  PCI devices and the root ports above them all report numa_node=-1, and npu-smi -t board has no NUMA field, so no
  mapping is exposed. The runs bind node 0 (single device) and node = rank on cards 8-15 (eight cards) by convention;
  the Methodology table and source comment record this.
- Binding rule (user, 2026-12-01; replaces the 2026-11-13 launcher-only rule): each machine is bound the way its users
  would have to, as listed in the Methodology table. Use the launcher's own binding where the accelerator reports its
  NUMA node and the launcher's placement matches it; otherwise bind each rank explicitly to its accelerator's node.
- Figures (media/) and the contributor list.
- Switch the DeepSpeedExamples links to deepspeedai/DeepSpeedExamples master once the branch merges.

Collected:
- Ascend 910B3 (64 GB cards, CANN 9.1.0, driver 26.1.1): single-device rows collected 2026-12-07 on device 15,
  3 reps, 10 timed steps + 1 warmup; the card and its root port report numa_node=-1, so the rows bind node 0's
  cores and memory (0-39). Model-tensor at seq 6144 for Qwen3-4B (1.309x; 3 reps; 3.860→2.938 s; peak 47.08 GB;
  no-offload 6144 OOM; collected 2026-12-07 on device 15) and seq 4096 for Qwen3.5-4B
  (1.301x; 3 reps; 3.943→3.039 s; peak 41.56 GB; no-offload 4096 OOM; collected 2026-12-07 on device 15); activation checkpoint at 128K packed 4K for Qwen3-4B and 72K dense for Qwen3.5-4B
  (1.02x / 1.01x; 3 reps; 36.525→35.770 s / 38.481→38.021 s; above the no-offload walls; collected 2026-12-07 on device 15; Qwen3.5 is dense because the NPU packed path lacks a causal_conv1d that honors seq_idx, and the packed probe is numerics_valid=false; H200 uses packed 4K with causal-conv1d); saved-activation offload at 12K for both models,
  3 reps, launcher-bound, collected 2026-12-07 on device 15: Qwen3-4B 1.21x (7.034→5.814 s) and
  Qwen3.5-4B 1.19x (8.514→7.133 s). Multi-device tables collected 2026-12-08 on chips 8-15, 3 reps;
  all-NPU copy bandwidth is collected on eight cards.
-->

# Efficient CPU Offload: Pinned Memory, NUMA Placement, and CPU Threads

## Introduction

CPU offload is an important technique for scaling training. By keeping model state or activations in host memory instead of accelerator memory, it reduces the accelerator memory a job needs, so a smaller or cheaper accelerator can train a model that would not otherwise fit, or a given accelerator can take on longer sequences. Its performance depends on efficient data transfers between accelerator and host memory, and on the host work around them. Three host-side settings control both: **pinning** the host buffers, **NUMA placement** of host memory and threads, and the number of **CPU threads** for host compute such as a CPU optimizer. Pinned host memory is locked in place and registered with the accelerator, so the accelerator can copy it directly; NUMA placement keeps a process's threads and host memory on the CPU socket nearest its accelerator.

This blog shows:

1. The performance impact of tuning these settings on four workloads (three offload training workloads and host-device copies), across three accelerator types, on single-device and multi-device runs.
2. How PyTorch-ecosystem frameworks support pinning, NUMA placement, and CPU threads.
3. Best practices.

The [benchmark README](https://github.com/sfc-gh-truwase/DeepSpeedExamples/tree/tjruwase/pin-memory-experiments/benchmarks/cpu_offload) in DeepSpeedExamples has the setup, the method, the settings for each framework, and the commands to reproduce every result.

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
| Huawei Ascend 910B3 | 4B; 14B for multi-device optimizer offload | 4B; 9B for multi-device optimizer offload |
| Intel Arc Pro B60 | *pending* | *pending* |

<!-- TODO: B60 model sizes once collected (BLOG_PLAN.md: Qwen3-0.6B or 1.7B, Qwen3.5-0.8B or 2B, by host RAM). -->

### Methodology

Every run is on a single host (multi-node runs were not tested), with randomly initialized models in bf16 at batch size 1. We picked a model size or sequence length that needs offload for stable training: without it, training either runs out of accelerator memory or runs so close to the limit that a small change can push it over. Model size and sequence length differ by machine, so compare results within a column, not across columns. <!-- Fit evidence (H200, ARXIV_DRAFT.md at 3d2fd3b). Saved-activation lengths are measured against training without checkpointing, its no-recomputation counterpart; plain checkpointing still fits them. single-device checkpoint offload 256K: plain checkpointing runs out of device memory on Qwen3.5-9B and fits Qwen3-8B with 3.7 GB to spare. Single-device saved-activation 64K: offloaded activations are about 7.3 MB per token per rank (about 480 GB at 64K), far beyond 141 GB, so no-offload training cannot fit (arithmetic, not a measured wall). Single-device model-tensor 4K: Qwen3-8B with AdamW on the GPU needs about 128 GB for weights, gradients, and optimizer state before activations (arithmetic, not measured). 8xH200 optimizer offload 4K: GPU AdamW does not fit Qwen3-32B and fits Qwen3.5-27B with about 14.5 GB to spare. 8xH200 checkpoint offload 256K per GPU: past the checkpointing-only walls (233,472 and 208,896 tokens per GPU). 8xH200 saved-activation 16K per GPU: past the no-checkpointing walls (14,336 and 10,240). On the Ascend 910B3 64 GB cards, the 12K saved-activation row is above the measured no-offload wall: Qwen3-4B passes at 7K and OOMs at 8K, and Qwen3.5-4B passes at 5K and OOMs at 6K, so 12K cannot fit; the 7.3 MB per token per rank arithmetic agrees (about 87 GB). Ascend and B60 lengths should follow the same rule. --> The benchmark README lists hardware and software versions.

Machines differ in what they tell a launcher about placement, so we bound each one the way its users would have to:

| | H200 | Ascend 910B3 | Arc Pro B60 |
|---|---|---|---|
| Host CPU | 2× Intel Xeon 8488C, 2 NUMA nodes | Huawei Kunpeng 920, 8 NUMA nodes; PCIe 5.0 x16 host link | *pending* |
| Accelerators in the host (used) | 8 (8) | 16 (8) | *pending* |
| Accelerator reports its NUMA node | Yes | No | *pending* |
| How each rank was bound | DeepSpeed's launcher | By convention, because no card-to-node mapping is exposed: node 0 for the single device; rank i → node i for eight cards. DeepSpeed's launcher with `--include` follows the same convention. | *pending* |

Each speedup compares pageable and pinned memory under the same binding, with each process's cores and memory on its accelerator's NUMA node. On the H200, each GPU reports its node, so we could confirm that DeepSpeed's launcher, which assigns cores in rank order, puts each rank on its GPU's node, and we used the launcher's binding. The Ascend NPUs report no node, and the PCIe root ports above them report no node either, so no launcher can discover a rank's accelerator node; there the single device binds node 0 and rank i binds node i by convention. These are different placement policies, not a card-to-node mapping: node 0 is a fixed reference for the single device, while the eight-card rows spread rank i to node i to distribute pinned host memory, so the same card 15 is rank 7 and binds node 7 there. A remote-node penalty is possible; the earlier Ascend measurement put it at about 26% on pinned device-to-host copies. On our host, DeepSpeed's launcher, which assigns cores in rank order, matched the per-rank numactl runs within about 0.5% on the eight-card optimizer and saved-activation launcher-matrix workloads (Qwen3-4B/Qwen3.5-4B, 4K/8K; except the Qwen3.5 pageable saved-activation cell at 2.4%) when given the visible device list via `--include`; torchrun's `--numa-binding=node` is unavailable on this torch build. The framework comparison below uses the H200 for the cross-framework claims and the Ascend for the launcher-versus-numactl comparison.

<!-- Sources: H200 host (EXPERIMENTS_HANDOFF.md huge-pages setup): 192 CPUs, GPU0-3 on node 0, GPU4-7 on node 1. Ascend host (PR #2): 16-card Atlas A3, 64 GB cards, 320 CPUs, PCIe 5.0 x16 host link, NPU PCI numa_node=-1. Ascend card-to-node mapping: the NPU PCI devices and their root ports all report numa_node=-1, and npu-smi -t board has no NUMA field, so no mapping is exposed; the single device binds node 0 and eight-card rank i binds node i. The 910B4 historical row is a separate PCIe Gen4 x16 machine, so its 25.97 GB/s does not bound the A3. B60 host. -->


### Single device: pinning speedup

<!-- FIGURE: media/single_device.png — pin speedup per workload, one panel per machine, Qwen3 and Qwen3.5 as separate bars. -->

| Workload | Model | H200 (Tokens) | Ascend 910B3 (Tokens) | Arc Pro B60 (Tokens) |
|----------|-------|---------------|-----------------------|----------------------|
| Model-tensor offload | Qwen3 | **2.73×** (4K) | **1.31×** (6K) | *pending* |
| | Qwen3.5 | **2.78×** (4K) | **1.30×** (4K) | *pending* |
| Activation checkpoint offload | Qwen3 | **1.15×** (256K) | **1.02×** (128K) | *pending* |
| | Qwen3.5 | **1.15×** (256K) | **1.01×** (72K) | *pending* |
| Saved-activation offload | Qwen3 | **2.74×** (64K) | **1.21×** (12K) | *pending* |
| | Qwen3.5 | **3.79×** (64K) | **1.19×** (12K) | *pending* |

Speedup is the pageable step time divided by the pinned step time, with both runs bound as described in the methodology, the fairest pageable baseline we found. On the H200, the 256K checkpoint-offload steps pack 4K-token samples, while saved-activation offload trains one 64K-token sequence. torchrun's binding covers CPU cores only, so it left H200 pageable steps up to 1.6× slower; its pin ratios ran 1.31× to 5.94×, against 1.15× to 3.79× with memory bound as well, overstating what pinning adds to a well-placed job. Pinning helped every training workload on the H200; on the Ascend 910B3 it helped model-tensor and saved-activation offload and made no measurable difference on the activation rows. The gain tracks how much of the step is copying: on the H200, model-tensor and saved-activation offload move the most data and gain the most, while checkpoint offload copies one tensor per layer and gains least. Qwen3.5 saved-activation offload gains most of all, plausibly because its linear-attention layers add compute only linearly with sequence length, so copies stay most of the step.

### Multiple devices: pinning, NUMA placement, and CPU threads

With several ranks on one host, the ranks share host memory, sockets, and cores, so placement and threads start to matter alongside pinning. The tables below start from an untuned launch (ranks unbound, memory pageable even though DeepSpeed pins by default, one OpenMP thread per rank), on 8×H200 and 8×Ascend 910B3. Each number is the untuned step time divided by the step time with the named setting changed; **All** changes every setting that applies to the workload. NUMA binding and **All** use each machine's binding from the methodology, except where noted below.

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

**Qwen3, 8×Ascend 910B3**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3-14B, 8K tokens per NPU | 1.11× | 1.02× | 1.58× | **1.81×** |
| Activation checkpoint offload, Qwen3-4B, 76K tokens per NPU | 1.02× | 1.01× | — | **1.02×** |
| Saved-activation offload, Qwen3-4B, 8K tokens per NPU | 1.16× | 1.21× | — | **1.58×** |

**Qwen3.5, 8×Ascend 910B3**

| Workload | Pinning | NUMA binding | CPU threads | All |
|----------|---------|--------------|-------------|-----|
| Optimizer offload, Qwen3.5-9B, 24K tokens per NPU | 1.05× | 1.02× | 1.22× | **1.28×** |
| Activation checkpoint offload, Qwen3.5-4B, 64K tokens per NPU | 1.01× | 1.00× | — | **1.01×** |
| Saved-activation offload, Qwen3.5-4B, 8K tokens per NPU | 1.04× | 1.25× | — | **1.57×** |

*Ascend 910B3 rows: 8 cards, 10 timed steps + 1 warmup. All rows are medians of three runs. Ratios use the untuned launch as the denominator; CPU threads is 40 unbound pageable threads on the optimizer row. The **All** column is bold. Optimizer, activation, and saved-activation rows are strict offload-necessity rows: no-offload OOMs at these shapes; the activation rows sit at 94–97% reserved, so their pinning gains are small (1.00–1.02×). The unbound Pinning arm on saved-activation is placement-sensitive: its three-run range is 1.10–1.20× on Qwen3 and 1.01–1.49× on Qwen3.5.*

On the Ascend 910B3 host, CPU threads are the largest single lever for optimizer offload (1.22× at 9B 24K and 1.58× at 14B 8K); pinning still adds 1.05–1.11×, and the full combination reaches 1.28–1.81×. Activation checkpoint offload stays around 1.00–1.02× at the memory edge. On saved-activation, pinning alone is placement-sensitive when the launch is unbound: its three-run medians are 1.16× on Qwen3 and 1.04× on Qwen3.5, with a range of 1.10–1.20× and 1.01–1.49× as the pinned host buffers land on different nodes. The bound NUMA and All step times reproduce to within 1–2%, so the reliable gain comes from combining pinning with binding: All reaches 1.57–1.58×. On eight cards the copy path itself is 4.37×/3.59× faster; the end-to-end ratios are smaller because only part of each step is copying. These rows keep the H200 pattern that All is the best combination.

*Arc Pro B60 multi-device training results: pending.* <!-- TODO: Arc Pro B60 multi-device training table. -->

<!-- Sources, Ascend 8-device, 2026-12-08, chips 8-15, 10 timed steps + 1 warmup (5 for saved). All ratios use the untuned unbound pageable one-thread launch. Optimizer rows are medians of three runs: Qwen3-14B 8K untuned 16.497/16.146/16.192 s, pinned 14.509/14.490/14.668 (1.114x), bound 15.714/15.780/15.833 (1.023x), 40 threads 10.883/10.243/10.144 (1.576x), All 8.959/8.942/8.948 (1.810x); Qwen3.5-9B 24K untuned 20.782/20.631/20.336 s, pinned 19.854/19.497/19.792 (1.047x), bound 20.218/20.284/20.196 (1.017x), 40 threads 16.979/16.930/16.801 (1.219x), All 16.079/16.077/16.091 (1.283x). Activation rows are medians of three runs: Qwen3-4B 76K ds_async packed 4K untuned 24.638/24.708/24.650 s, pinned 24.196/24.257/24.217 (1.018x), bound 24.500/24.524/24.479 (1.007x), All 24.259/24.160/24.296 (1.016x), res 57.80; Qwen3.5-4B 64K ds_async dense untuned 31.492/31.497/31.534 s, pinned 31.143/31.144/31.142 (1.011x), bound 31.379/31.387/31.389 (1.004x), All 31.141/31.137/31.140 (1.012x), res 59.73. Saved rows are medians of three per-run ratios: the unbound pinned arm is placement-sensitive, while bound NUMA/All step times reproduce within 1-2% across three runs. Qwen3-4B 8K three runs: untuned 4.272/4.431/4.781 s, pinned 3.571/4.045/4.108 s (ratios 1.197/1.095/1.164, median 1.164), bound 3.646/3.661/3.661 (median 1.210), All 2.801/2.811/2.835 (median 1.576); Qwen3.5-4B 8K: untuned 5.654/5.353/5.817 s, pinned 3.803/5.281/5.581 (ratios 1.487/1.014/1.042, median 1.042), bound 4.520/4.520/4.517 (median 1.251), All 3.605/3.608/3.605 (median 1.568). No-offload OOM: 14B 8K (tried 3.46 GiB, free 1.99), 9B 24K (tried 11.37 GiB, free 10.50), activation 76K (tried 22.03 GiB logits) and 64K (tried 30.31 GiB logits), both saved 8K rows. Bound pageable -> bound pinned (the bound-ratio note for the Pinning column, which uses the untuned launch in the table): activation 1.01x/1.01x; saved-activation 1.30x (Qwen3) and 1.25x (Qwen3.5). The optimizer matrix has no bound pinned arm without the 40-thread change (All adds 40 threads), so the optimizer bound-to-bound ratio is not reported; the earlier 1.09x/1.04x mixed the bound pageable and unbound pinned arms. The earlier saved 1.02x/1.19x used the same mixed denominator, which does not close the table's NUMA x bound-pinning = All decomposition. -->

<!-- Sources, optimizer offload: Pinning, NUMA binding, and All from job-20261113T151443Z, all against that job's untuned launch (torchrun unbound, one thread). Qwen3-32B untuned 28.83 s; pinned 17.18 s (1.68x); torchrun --numa-binding=node 32.52 s (0.89x); deepspeed --bind_cores_to_rank pageable 15.35 s (1.88x), pinned 9.71 s (2.97x). Qwen3.5-27B untuned 22.82 s; pinned 14.06 s (1.62x); torchrun binding 21.33 s (1.07x); DeepSpeed launcher pageable 12.61 s (1.81x), pinned 7.97 s (2.86x). CPU threads from job-20261111T024327Z (unbound, 12 threads, pageable): 30.16 -> 20.02 s (1.51x), 22.71 -> 14.67 s (1.55x). Earlier drafts divided the Nov 11 untuned step by later launcher times (3.08x, 1.96x, 2.84x, 1.80x); replaced 2026-11-14. Activation checkpoint: job-20261112T192249Z. Saved-activation: job-20261110T223544Z. -->

Notes on the tables:

- A dash means the setting does not apply: the activation and saved-activation rows keep the optimizer on the GPU and the benchmark has no host optimizer to thread, so the CPU-threads column is not reported there.
- On the H200, DeepSpeed's launcher always sets threads along with binding, so for optimizer offload the NUMA binding column uses torchrun's core-only binding with one thread. It did not help (0.89× and 1.07×), because torchrun binds cores but not memory. For optimizer offload on the Ascend 910B3, the NUMA binding column uses per-rank numactl (`--cpunodebind=N --preferred=N`, where N is the rank, because the NPUs report no NUMA node); it helped slightly (1.03-1.05x). This column is an ablation that isolates NUMA binding; the published **All** column uses DeepSpeed's launcher.
- On the H200, with pinning off, DeepSpeed's binding and threads together gave 1.88× on Qwen3-32B and 1.81× on Qwen3.5-27B; with pinning on, that launch is the **All** column.
- On the H200, the optimizer-offload CPU threads column comes from an earlier job, against the untuned launch in that job.
- On the H200, the checkpoint-offload rows pack 4K-token samples into each step; the saved-activation rows train one 16K-token sequence per GPU. On the Ascend 910B3, the activation rows use 76K tokens per NPU for Qwen3 and 64K for Qwen3.5; the saved-activation rows train one 8K-token sequence per NPU.

On the H200, because the starting point is unbound and pageable, the Pinning column also recovers some of the slowdown that binding fixes. Against a pageable run bound by DeepSpeed's launcher, pinning alone was 1.10× for Qwen3-8B checkpoint offload and 2.53× (Qwen3-8B) and 2.57× (Qwen3.5-9B) for saved-activation offload.

Offload is also what makes these runs fit. With the optimizer on the GPU, checkpoint offload fit 2.25× as many tokens per GPU as plain checkpointing on Qwen3-8B, and at least 1.98× as many on Qwen3.5-9B. Saved-activation offload fit 2.29× (Qwen3-8B) and 2.40× (Qwen3.5-9B) as many tokens as training without checkpointing, but still far fewer than checkpointing, so for long sequences on this machine checkpointing remains the better choice over saved-activation offload.

### Host-device copies

The step-time gains come from faster copies. The table gives the pinned speedup for 256 MiB copies in each direction, per device, bound to the accelerator's NUMA node, with one device copying and with every device in the host copying at once (eight on each of the H200 and Ascend 910B3 servers, bound by DeepSpeed's launcher).

<!-- FIGURE: media/h2d_d2h.png — pinned speedup per direction, one panel per machine, one device and all devices copying. -->

| Machine | Direction | One accelerator copying | All accelerators copying |
|---------|-----------|--------------------|---------------------|
| H200 | Host to device | **5.3×** | **3.3×** |
| H200 | Device to host | **3.1×** | **1.7×** |
| Ascend 910B3 | Host to device | **2.24×** | **4.37×** |
| Ascend 910B3 | Device to host | **2.25×** | **3.59×** |
| Arc Pro B60 | Host to device | *pending* | *pending* |
| Arc Pro B60 | Device to host | *pending* | *pending* |

<!-- Sources: H200 one device under deepspeed --bind_cores_to_rank --bind_core_list=0-47: 10.36 -> 55.40 (H2D), 17.59 -> 54.95 (D2H) GB/s (job-20261113T215205Z, median of 3); all eight: 8.57 -> 27.91, 15.00 -> 26.18 GB/s per GPU (job-20261113T151443Z). Ascend 910B3 (same h2d_d2h/bench.py as the H200: accelerator events, 256 MiB, pageable vs native-registered; single device and eight cards under DeepSpeed's launcher; median of 3): single pageable 19.04/18.76, native-registered 42.56/42.17; eight pageable 9.17/10.85, native-registered 40.04/38.94. Native/pageable: 2.24x/2.25x single, 4.37x/3.59x eight. The native arm is the one the PR ships: `posix_memalign` + `mlock` host memory registered with `aclrtHostRegisterV2(ACL_HOST_REG_MAPPED)`. -->

Only part of a step is copying: on one H200, host-to-device copies were 5.3× faster and device-to-host copies 3.1× faster, while training steps were 1.15× to 3.79× faster. On the Ascend 910B3, the copy-path speedup is 2.24×/2.25× with one device and 4.37×/3.59× with eight; unlike the H200, the Ascend pinned speedup grows with eight cards. With all eight H200 GPUs copying, pinned bandwidth per GPU halves while pageable bandwidth falls only 15–17%, so the speedup shrinks; training copies hit the same ceiling. Placement also starts to reach pinned copies: with all eight GPUs copying, unbound pinned device-to-host copies were 19% slower than under either launcher's binding, while with one GPU they were unchanged.

### What the results show

- **Pinning is the biggest single lever when the step is copy-bound.** From an untuned start, it alone made 8-GPU Qwen3-8B saved-activation offload 5.98× faster, against 2.49× for NUMA binding alone. Against a bound pageable run it was still 2.53×.
- **When the CPU computes, threads matter as much as pinning.** With the optimizer offloaded, CPU Adam is host compute that pinning cannot speed up. On 8-GPU Qwen3-32B, giving it 12 threads per rank was worth 1.51×, close to pinning's 1.68×, and all three settings together gave 2.97×. The settings interact: a pinned step with one thread was still slower than a pageable step with binding and threads.
- **Pinning makes placement matter less, not zero.** On 8×H200, binding moved the pageable step by up to 2.8×, a gain binding cores alone did not capture. The pinned step moved by about 5% or less, except on Qwen3.5: 23% for saved-activation offload and 11% for optimizer offload with 12 threads; binding cores alone closed both. An unbound comparison can overstate the benefit of pinning by up to 2.4×.
- **Contention caps multi-device pinned copies.** With all eight H200 GPUs copying at once, the per-GPU pin advantage shrank from 5.3× to 3.3× host to device.
- **Registration, not page-locking, makes host memory fast on the H200.** Memory that was locked but not registered with the device driver copied at pageable speed.
- **Some settings did not help on the H200; huge pages are machine-dependent.** On the H200, huge pages changed step time by at most 4% once placement was fixed, and the two pinning backends tied once memory was registered. Treat huge pages as a pageable-bandwidth knob, not a pinning substitute.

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

Can launcher binding replace binding each process by hand with a low-level tool such as numactl? On the H200, DeepSpeed's launcher matched it within 3% of step time on every training workload, single and multi-device. On the Ascend 910B3 it matched the per-rank numactl runs within about 0.5% (median) on the eight-card optimizer and saved-activation launcher-matrix workloads (Qwen3-4B/Qwen3.5-4B, 4K/8K; except the Qwen3.5 pageable saved-activation cell at 2.4%), given the visible device list via `--include`. The optimizer comparison is at the 4B shapes, not the published 14B 8K / 9B 24K rows; the saved pageable cell is wait-bound, so the pinned cell is the sensitive one. torchrun's `--numa-binding=node` is unavailable on this torch build. On the H200, torchrun's binding matched numactl on pinned steps once the thread count was set to match. Some gaps remain, and we see them as areas for the frameworks to improve:

- **DeepSpeed's launcher** assigns cores by rank order, not by each accelerator's location, so it binds correctly only when that order lines up with the accelerators' NUMA nodes, as on our H200 host. Its memory binding is strict, so a rank cannot spill to the other node when its own fills up. On a multi-socket host, a single process binds memory only when told which cores to use.
- **torchrun** binds cores but not memory, which leaves pageable training steps slow, and it does not set threads to match the binding.
- **Accelerators that do not report their NUMA node**, such as the Ascend NPUs on our host, leave every launcher without the information it needs to place a rank by its accelerator. DeepSpeed's launcher still matched the per-rank numactl runs there within about 0.5% at the launcher-matrix shapes (Qwen3-4B/Qwen3.5-4B, 4K/8K; except the Qwen3.5 pageable saved-activation cell at 2.4%) when given the visible device list via `--include`, with both following the rank-order convention; torchrun could not bind at all on this torch build. A launcher option that takes each accelerator's node from the user would close this gap.

<!-- Evidence: ARXIV_DRAFT.md at 3d2fd3b. Single H200 (job-20261113T215205Z), DeepSpeed launcher vs per-process numactl --cpunodebind --preferred, pageable -> pinned: model-tensor 10.55 -> 3.86 vs 10.36 -> 3.75 s; checkpoint 256K 52.07 -> 45.44 vs 52.04 -> 45.42 s; saved-activation 64K 90.81 -> 33.11 vs 89.91 -> 33.06 s. 8xH200: saved-activation pin 2.53x vs 2.56x (Qwen3-8B), 2.57x vs 2.55x (Qwen3.5-9B); optimizer offload 15.41 -> 9.78 vs 15.53 -> 9.73 s; copies within 0.4 GB/s. torchrun pageable lags (single H200 saved-activation 124.67 s vs 90.81 s), pinned ties. Gaps from deepspeed/utils/numa.py (cores by local rank; -m only when a rank's cores fit one node; no core list = all physical cores, so no -m with one process) and torch/numa/binding.py (numactl --physcpubind only). Because the launcher matches numactl, the numactl-bound H200 results the blog still cites (registration, huge pages, backend tie) carry over; a launcher rerun is not required. Ascend 8-card launcher parity (2026-12-09, chips 8-15): optimizer Qwen3-4B pageable 1.949 vs 1.949 s, pinned 1.891 vs 1.891; Qwen3.5-4B 2.344 vs 2.345, 2.288 vs 2.287; saved Qwen3-4B 10.636 vs 10.638, 2.808 vs 2.816; Qwen3.5-4B 12.474 vs 12.176 (2.4%), 3.600 vs 3.618 (DeepSpeed launcher vs per-rank numactl; every cell within about 0.5% except the Qwen3.5 pageable saved cell). Rank N -> cores 40N-40N+39, OMP 40; unbound gets all 320. The launcher needs `--include=localhost:8,9,10,11,12,13,14,15`; `--num_gpus=8` ignores ASCEND_RT_VISIBLE_DEVICES and uses cards 0-7. torchrun --numa-binding=node is unavailable: its binding path calls the CUDA-only device-properties API and raises on this torch build. -->

The [benchmark README](https://github.com/sfc-gh-truwase/DeepSpeedExamples/tree/tjruwase/pin-memory-experiments/benchmarks/cpu_offload) lists the flags and settings for each framework.

## Best practices

- **Keep pinning on.** It helped every workload we measured; turn it off only when the job cannot lock enough host memory for its offloaded buffers. Pinning has an upfront cost: allocating a pinned buffer faults in and registers every page, so it pays off for buffers reused step after step, as offloaded buffers are. For a one-off transfer of a large buffer, that setup can outweigh the faster copy.
- **Bind each rank to its accelerator's NUMA node.** On the H200, with pinned memory and threads set, binding cores was enough. If pinning is not an option, use DeepSpeed's launcher with core binding turned on, which binds each rank's memory as well as its cores; binding cores alone is not enough for pageable memory. If your accelerator does not report its NUMA node, find the node each card is attached to and bind each rank to it yourself. If the host's PCIe topology exposes no node either, bind by convention (for example, rank i to node i), record the choice, and say so.
- **Give a CPU optimizer all the cores its rank owns.**
- **Measure on your own host, against a bound baseline.** Results do not transfer between machines.
- **Don't count on huge pages or a different pinning backend for speed.** On the H200, huge pages changed step time by at most 4%, and the two backends tied. Use huge pages only where pinning is not an option.

## Conclusion

CPU offload buys capacity with host memory, and three host-side settings decide how much speed that capacity costs. Pinning is the biggest single lever when the step is dominated by copies: against a bound pageable baseline, it made DeepSpeed ZeRO CPU offload 2.73× to 2.78× faster on one H200, and our saved-activation offload recipe up to 3.79× faster on one H200 and 2.57× on eight. When the CPU computes, as with an offloaded optimizer, CPU threads matter as much, and the three settings together made an 8-GPU optimizer-offload step 2.86× to 2.97× faster than an untuned launch. Keep pinning on, bind each rank to its accelerator's NUMA node, and give the CPU optimizer its cores.

As future work, we plan to extend this study to machines where the CPU and accelerator share a coherent chip-to-chip (C2C) link instead of PCIe, such as NVIDIA Grace Hopper and Grace Blackwell. There, the accelerator can access host memory over that link, including pageable memory, and accelerator memory can appear as its own NUMA node. Whether pinning, NUMA placement, and CPU threads play the same roles there is an open question.

The benchmarks, the settings for each framework, and the commands to reproduce every result are in [DeepSpeedExamples `benchmarks/cpu_offload`](https://github.com/sfc-gh-truwase/DeepSpeedExamples/tree/tjruwase/pin-memory-experiments/benchmarks/cpu_offload). <!-- TODO: switch to deepspeedai/DeepSpeedExamples master. -->

## Contributors

<!-- TODO: contributor list (DeepSpeed, Snowflake, Intel, Huawei Ascend). -->
