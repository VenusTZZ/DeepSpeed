<!--
EDITOR NOTES (not rendered). Short blog, 2026-11-13. There is no long report (dropped 2026-11-14): the how (flags per framework,
setup, method, reproduction commands) lives in the DeepSpeedExamples benchmarks/cpu_offload README. Table values
are in the hidden source comments below. Headings follow the blog layout in LAYOUT.md.

Blocks publish:
- Intel Arc Pro B60: every result (single and multi-device) is not collected.
- Ascend 910B3: results are in PR #2 (sfc-gh-truwase/DeepSpeed), under review. Before publishing them, confirm the NUMA
  node each card is attached to (from the host's PCIe topology) and that every run bound to it: the NPUs report
  numa_node=-1, and the 2026-11-25/28 runs bound node 0 (single device) and node = rank on cards 8-15 (eight cards)
  without that check.
- Binding rule (user, 2026-12-01; replaces the 2026-11-13 launcher-only rule): each machine is bound the way its users
  would have to, as listed in the Methodology table. Use the launcher's own binding where the accelerator reports its
  NUMA node and the launcher's placement matches it; otherwise bind each rank explicitly to its accelerator's node.
- Figures (media/) and the contributor list.
- Switch the DeepSpeedExamples links to deepspeedai/DeepSpeedExamples master once the branch merges.

Collected:
- Ascend 910B3 (64 GB cards, CANN 9.1.0, driver 26.1.1): single-device rows collected 2026-11-25 on one
  64 GB card bound to the accelerator's NUMA node (DeepSpeed's launcher for model-tensor and saved-activation,
  numactl for activation and the single-device copy), 10 timed steps, 1 warmup, 1 repeat. Model-tensor at seq 2048
  (1.29x Qwen3-4B, 1.27x Qwen3.5-4B; re-collected 2026-11-28 on device 7); activation checkpoint at 64K (Qwen3-4B 1.01x packed 4K,
  Qwen3.5-4B 1.00x dense, native pin backend); saved-activation offload at 24K Qwen3-4B (1.15x) and
  16K Qwen3.5-4B (1.11x). Multi-device training tables collected
  2026-11-25; all-NPU copy bandwidth is collected on eight cards.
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
| Huawei Ascend 910B3 | 4B | 4B |
| Intel Arc Pro B60 | *pending* | *pending* |

<!-- TODO: B60 model sizes once collected (BLOG_PLAN.md: Qwen3-0.6B or 1.7B, Qwen3.5-0.8B or 2B, by host RAM). -->

### Methodology

Every run is on a single host (multi-node runs were not tested), with randomly initialized models in bf16 at batch size 1. We picked a model size or sequence length that needs offload for stable training: without it, training either runs out of accelerator memory or runs so close to the limit that a small change can push it over. Model size and sequence length differ by machine, so compare results within a column, not across columns. <!-- Fit evidence (H200, ARXIV_DRAFT.md at 3d2fd3b). Saved-activation lengths are measured against training without checkpointing, its no-recomputation counterpart; plain checkpointing still fits them. single-device checkpoint offload 256K: plain checkpointing runs out of device memory on Qwen3.5-9B and fits Qwen3-8B with 3.7 GB to spare. Single-device saved-activation 64K: offloaded activations are about 7.3 MB per token per rank (about 480 GB at 64K), far beyond 141 GB, so no-offload training cannot fit (arithmetic, not a measured wall). Single-device model-tensor 4K: Qwen3-8B with AdamW on the GPU needs about 128 GB for weights, gradients, and optimizer state before activations (arithmetic, not measured). 8xH200 optimizer offload 4K: GPU AdamW does not fit Qwen3-32B and fits Qwen3.5-27B with about 14.5 GB to spare. 8xH200 checkpoint offload 256K per GPU: past the checkpointing-only walls (233,472 and 208,896 tokens per GPU). 8xH200 saved-activation 16K per GPU: past the no-checkpointing walls (14,336 and 10,240). Ascend and B60 lengths should follow the same rule. --> The benchmark README lists hardware and software versions.

Machines differ in what they tell a launcher about placement, so we bound each one the way its users would have to:

| | H200 | Ascend 910B3 | Arc Pro B60 |
|---|---|---|---|
| Host CPU | 2× Intel Xeon 8488C, 2 NUMA nodes | Huawei Kunpeng 920, 8 NUMA nodes | *pending* |
| Accelerators in the host (used) | 8 (8) | 16 (8) | *pending* |
| Accelerator reports its NUMA node | Yes | No | *pending* |
| How each rank was bound | DeepSpeed's launcher | Explicitly, to its accelerator's NUMA node | *pending* |

Each speedup compares pageable and pinned memory under the same binding, with each process's cores and memory on its accelerator's NUMA node. On the H200, each GPU reports its node, so we could confirm that DeepSpeed's launcher, which assigns cores in rank order, puts each rank on its GPU's node, and we used the launcher's binding. The Ascend NPUs report no node, so no launcher can place a rank by its accelerator; there, as any user of that machine would have to, we bound each rank to the node its card is attached to. The framework comparison below uses only the H200, where the launchers can be compared on equal terms.

<!-- Sources: H200 host (EXPERIMENTS_HANDOFF.md huge-pages setup): 192 CPUs, GPU0-3 on node 0, GPU4-7 on node 1. Ascend host (PR #2): 16-card Atlas A3, 64 GB cards, 320 CPUs, NPU PCI numa_node=-1. TODO: Ascend card-to-node mapping (see editor notes); B60 host. -->


### Single device: pinning speedup

<!-- FIGURE: media/single_device.png — pin speedup per workload, one panel per machine, Qwen3 and Qwen3.5 as separate bars. -->

| Workload | Model | H200 (Tokens) | Ascend 910B3 (Tokens) | Arc Pro B60 (Tokens) |
|----------|-------|---------------|-----------------------|----------------------|
| Model-tensor offload | Qwen3 | **2.73×** (4K) | **1.29×** (2K) | *pending* |
| | Qwen3.5 | **2.78×** (4K) | **1.27×** (2K) | *pending* |
| Activation checkpoint offload | Qwen3 | **1.15×** (256K) | **1.01×** (64K) | *pending* |
| | Qwen3.5 | **1.15×** (256K) | **1.00×** (64K) | *pending* |
| Saved-activation offload | Qwen3 | **2.74×** (64K) | **1.15×** (24K) | *pending* |
| | Qwen3.5 | **3.79×** (64K) | **1.11×** (16K) | *pending* |

<!-- TODO: B60 column (model sizes per BLOG_PLAN.md). Earlier unbound Ascend 910B4 placeholders, not publishable because they are unbound: Qwen3-4B model-tensor 1.85x (1K), 1.47x (2K), checkpoint 1.23x (8K), saved-activation 1.14x (2K); Qwen3.5-4B model-tensor 1.32x (512), 1.29x (1K), checkpoint 1.08x (8K). -->

Speedup is the pageable step time divided by the pinned step time, with both runs bound as described in the methodology, the fairest pageable baseline we found. On the H200, the 256K checkpoint-offload steps pack 4K-token samples, while saved-activation offload trains one 64K-token sequence. torchrun's binding covers CPU cores only, so it left H200 pageable steps up to 1.6× slower; its pin ratios ran 1.31× to 5.94×, against 1.15× to 3.79× with memory bound as well, overstating what pinning adds to a well-placed job. Pinning helped every training workload on the H200. On the Ascend 910B3 it helped model-tensor offload (1.27-1.29x), saved-activation offload at 24K (1.15x) and 16K (1.11x), and the Qwen3 activation row (1.01x), and was at parity on the Qwen3.5 activation row (1.00x). The gain tracks how much of the step is copying: on the H200, model-tensor and saved-activation offload move the most data and gain the most, while checkpoint offload copies one tensor per layer and gains least. Qwen3.5 saved-activation offload gains most of all, plausibly because its linear-attention layers add compute only linearly with sequence length, so copies stay most of the step.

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

| Workload | Pinning (bound) | NUMA binding | CPU threads | All |
|----------|-----------------|--------------|-------------|-----|
| Optimizer offload, Qwen3-4B, 4K tokens per GPU | 1.14× | 1.02× | 1.80× | **2.03×** |
| Activation checkpoint offload, Qwen3-4B, 64K tokens per GPU | 1.02× | 1.01× | — | **1.02×** |
| Saved-activation offload, Qwen3-4B, 8K tokens per GPU | 1.27× | 1.52× | — | **1.94×** |

**Qwen3.5, 8×Ascend 910B3**

| Workload | Pinning (bound) | NUMA binding | CPU threads | All |
|----------|-----------------|--------------|-------------|-----|
| Optimizer offload, Qwen3.5-4B, 4K tokens per GPU | 1.12× | 1.03× | 1.63× | **1.91×** |
| Activation checkpoint offload, Qwen3.5-4B, 32K tokens per GPU | 1.01× | 1.00× | — | **1.02×** |
| Saved-activation offload, Qwen3.5-4B, 8K tokens per GPU | 1.26× | 1.26× | — | **1.59×** |

*Ascend 910B3 rows: 8 cards. Pinning is against a bound pageable baseline; NUMA binding and All are against the untuned unbound launch. Bold marks the largest ratio in each Ascend row.*

On the Ascend 910B3 host, increasing the CPU thread count also improves optimizer offload, and the full combination reaches 1.91–2.03×. Activation checkpoint offload is around 1.01–1.02×. Pinning adds 1.12–1.27× on optimizer and saved-activation, and All reaches 1.59–1.94× for saved-activation. These rows keep the H200 pattern that All is the best combination, and pinning and placement work together.

*Arc Pro B60 multi-device training results: pending.* <!-- TODO: Arc Pro B60 multi-device training table. -->

<!-- Sources, Ascend 8-device, 2026-11-25, chips 8-15, 10 steps, 1 warmup (5 for saved). Pinning / NUMA / All: optimizer Qwen3-4B 1.14x / 1.02x / 2.03x, Qwen3.5-4B 1.12x / 1.03x / 1.91x; activation Qwen3-4B 1.02x / 1.01x / 1.02x, Qwen3.5-4B 1.01x / 1.00x / 1.02x; saved-activation Qwen3-4B 1.27x / 1.52x / 1.94x, Qwen3.5-4B 1.26x / 1.26x / 1.59x. CPU threads: 1.80x / 1.63x. -->

<!-- Sources, optimizer offload: Pinning, NUMA binding, and All from job-20261113T151443Z, all against that job's untuned launch (torchrun unbound, one thread). Qwen3-32B untuned 28.83 s; pinned 17.18 s (1.68x); torchrun --numa-binding=node 32.52 s (0.89x); deepspeed --bind_cores_to_rank pageable 15.35 s (1.88x), pinned 9.71 s (2.97x). Qwen3.5-27B untuned 22.82 s; pinned 14.06 s (1.62x); torchrun binding 21.33 s (1.07x); DeepSpeed launcher pageable 12.61 s (1.81x), pinned 7.97 s (2.86x). CPU threads from job-20261111T024327Z (unbound, 12 threads, pageable): 30.16 -> 20.02 s (1.51x), 22.71 -> 14.67 s (1.55x). Earlier drafts divided the Nov 11 untuned step by later launcher times (3.08x, 1.96x, 2.84x, 1.80x); replaced 2026-11-14. Activation checkpoint: job-20261112T192249Z. Saved-activation: job-20261110T223544Z. -->

Notes on the tables:

- A dash means the setting does not apply: the activation workloads keep the optimizer on the GPU, so there is no host compute to thread.
- On the H200, DeepSpeed's launcher always sets threads along with binding, so for optimizer offload the NUMA binding column uses torchrun's core-only binding with one thread. It did not help (0.89× and 1.07×), because torchrun binds cores but not memory. For optimizer offload on the Ascend 910B3, the NUMA binding column uses per-rank numactl (`--cpunodebind=N --preferred=N`, where N is the rank, because the NPUs report no NUMA node); it helped slightly (1.02-1.03x).
- On the H200, with pinning off, DeepSpeed's binding and threads together gave 1.88× on Qwen3-32B and 1.81× on Qwen3.5-27B; with pinning on, that launch is the **All** column.
- On the H200, the optimizer-offload CPU threads column comes from an earlier job, against the untuned launch in that job.
- On the H200, the checkpoint-offload rows pack 4K-token samples into each step; the saved-activation rows train one 16K-token sequence per GPU. On the Ascend 910B3, the activation rows use 64K tokens per GPU for Qwen3 and 32K for Qwen3.5; the saved-activation rows train one 8K-token sequence per GPU.

On the H200, because the starting point is unbound and pageable, the Pinning column also recovers some of the slowdown that binding fixes. Against a pageable run bound by DeepSpeed's launcher, pinning alone was 1.10× for Qwen3-8B checkpoint offload and 2.53× (Qwen3-8B) and 2.57× (Qwen3.5-9B) for saved-activation offload.

Offload is also what makes these runs fit. With the optimizer on the GPU, checkpoint offload fit 2.25× as many tokens per GPU as plain checkpointing on Qwen3-8B, and at least 1.98× as many on Qwen3.5-9B. Saved-activation offload fit 2.29× (Qwen3-8B) and 2.40× (Qwen3.5-9B) as many tokens as training without checkpointing, but still far fewer than checkpointing, so for long sequences on this machine checkpointing remains the better choice over saved-activation offload.

### Host-device copies

The step-time gains come from faster copies. The table gives the pinned speedup for 256 MiB copies in each direction, per device, bound to the accelerator's NUMA node, with one device copying and with every device in the host copying at once (eight on each of the H200 and Ascend 910B3 servers, bound by DeepSpeed's launcher).

<!-- FIGURE: media/h2d_d2h.png — pinned speedup per direction, one panel per machine, one device and all devices copying. -->

| Machine | Direction | One accelerator copying | All accelerators copying |
|---------|-----------|--------------------|---------------------|
| H200 | Host to device | **5.3×** | **3.3×** |
| H200 | Device to host | **3.1×** | **1.7×** |
| Ascend 910B3 (native pin) | Host to device | **2.24×** | **4.37×** |
| Ascend 910B3 (native pin) | Device to host | **2.25×** | **3.59×** |
| Arc Pro B60 | Host to device | *pending* | *pending* |
| Arc Pro B60 | Device to host | *pending* | *pending* |

<!-- Sources: H200 one device under deepspeed --bind_cores_to_rank --bind_core_list=0-47: 10.36 -> 55.40 (H2D), 17.59 -> 54.95 (D2H) GB/s (job-20261113T215205Z, median of 3); all eight: 8.57 -> 27.91, 15.00 -> 26.18 GB/s per GPU (job-20261113T151443Z). Ascend 910B3: pageable 19.04/18.76/9.17/10.85 GB/s (single/8-card, H2D/D2H); native 42.56/42.17/40.04/38.94 GB/s. Native/pageable: 2.24x/2.25x single, 4.37x/3.59x 8-card. -->

Only part of a step is copying: on one H200, host-to-device copies were 5.3× faster and device-to-host copies 3.1× faster, while training steps were 1.15× to 3.79× faster. On the Ascend 910B3, the pageable arm moves 19.04/18.76 GB/s; the native arm moves 42.56/42.17 GB/s, giving 2.24×/2.25× with one device and 4.37×/3.59× with eight. Against the H200 (one device: pageable 10.36/17.59, native 55.40/54.95 GB/s; eight devices per GPU: pageable 8.57/15.00, native 27.91/26.18), Ascend's pageable arm is faster with one device, while its native arm is slower with one device but holds up better at eight. With all eight H200 GPUs copying, pinned bandwidth per GPU halves while pageable bandwidth falls only 15–17%, so the speedup shrinks. The halving is consistent with GPU pairs sharing PCIe switch uplinks on our server, though a cap on total host bandwidth would look the same; pageable copies are limited by CPU staging rather than the link. On the Ascend 910B3, eight devices barely move the native bandwidth (42.56/42.17 to 40.04/38.94 GB/s), so multi-card scaling does not add a large bandwidth penalty; the pageable arm falls instead (19.04/18.76 to 9.17/10.85 GB/s). Pinned copies in eight-GPU training ran at the same ceiling as this benchmark. Placement also starts to reach pinned copies: with all eight GPUs copying, unbound pinned device-to-host copies were 19% slower than under either launcher's binding, while with one GPU they were unchanged.

### What the results show

- **Pinning is the biggest single lever when the step is copy-bound.** From an untuned start, it alone made 8-GPU Qwen3-8B saved-activation offload 5.98× faster, against 2.49× for NUMA binding alone. Against a bound pageable run it was still 2.53×.
- **When the CPU computes, threads matter as much as pinning.** With the optimizer offloaded, CPU Adam is host compute that pinning cannot speed up. On 8-GPU Qwen3-32B, giving it 12 threads per rank was worth 1.51×, close to pinning's 1.68×, and all three settings together gave 2.97×. The settings interact: a pinned step with one thread was still slower than a pageable step with binding and threads.
- **Pinning makes placement matter less, not zero.** On 8×H200, binding moved the pageable step by up to 2.8×, a gain binding cores alone did not capture. The pinned step moved by about 5% or less, except on Qwen3.5: 23% for saved-activation offload and 11% for optimizer offload with 12 threads; binding cores alone closed both. An unbound comparison can overstate the benefit of pinning by up to 2.4×.
- **Contention caps multi-device pinned copies.** With all eight H200 GPUs copying at once, the per-GPU pin advantage shrank from 5.3× to 3.3× host to device.
- **Registration, not page-locking, makes host memory fast on the H200.** Memory that was locked but not registered with the device driver copied at pageable speed.
- **Some settings did not help on the H200; huge pages are machine-dependent.** On the H200, huge pages changed step time by at most 4% once placement was fixed, and the two pinning backends tied once memory was registered. On the Ascend 910B3, an earlier 4K-dense page-size sweep (not the current single-device rows; different shapes) showed that 2 MiB pages shorten the pageable arm but do not close the model-tensor pin gap; the sweep did not cover the current Qwen3.5 2K row. See `EXPERIMENTS_HANDOFF.md` §2 item 12 for the sweep summary. Huge pages narrow the gap but cannot replace pinning, and in that sweep the saved-activation 2 MiB arm had only 0.812 coverage, below our 0.90 gate, so we did not adopt it. Treat huge pages as a pageable-bandwidth knob, not a pinning substitute.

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

Can launcher binding replace binding each process by hand with a low-level tool such as numactl? On the H200, DeepSpeed's launcher matched it within 3% of step time on every training workload, single and multi-device. torchrun's binding matched it on pinned steps once the thread count was set to match. Some gaps remain, and we see them as areas for the frameworks to improve:

- **DeepSpeed's launcher** assigns cores by rank order, not by each accelerator's location, so it binds correctly only when that order lines up with the accelerators' NUMA nodes, as on our H200 host. Its memory binding is strict, so a rank cannot spill to the other node when its own fills up. On a multi-socket host, a single process binds memory only when told which cores to use.
- **torchrun** binds cores but not memory, which leaves pageable training steps slow, and it does not set threads to match the binding.
- **Accelerators that do not report their NUMA node**, such as the Ascend NPUs on our host, leave every launcher without the information it needs to place a rank by its accelerator, so users must bind each rank themselves. A launcher option that takes each accelerator's node from the user would close this gap.

<!-- Evidence: ARXIV_DRAFT.md at 3d2fd3b. Single H200 (job-20261113T215205Z), DeepSpeed launcher vs per-process numactl --cpunodebind --preferred, pageable -> pinned: model-tensor 10.55 -> 3.86 vs 10.36 -> 3.75 s; checkpoint 256K 52.07 -> 45.44 vs 52.04 -> 45.42 s; saved-activation 64K 90.81 -> 33.11 vs 89.91 -> 33.06 s. 8xH200: saved-activation pin 2.53x vs 2.56x (Qwen3-8B), 2.57x vs 2.55x (Qwen3.5-9B); optimizer offload 15.41 -> 9.78 vs 15.53 -> 9.73 s; copies within 0.4 GB/s. torchrun pageable lags (single H200 saved-activation 124.67 s vs 90.81 s), pinned ties. Gaps from deepspeed/utils/numa.py (cores by local rank; -m only when a rank's cores fit one node; no core list = all physical cores, so no -m with one process) and torch/numa/binding.py (numactl --physcpubind only). Because the launcher matches numactl, the numactl-bound H200 results the blog still cites (registration, huge pages, backend tie) carry over; a launcher rerun is not required. -->

The [benchmark README](https://github.com/sfc-gh-truwase/DeepSpeedExamples/tree/tjruwase/pin-memory-experiments/benchmarks/cpu_offload) lists the flags and settings for each framework.

## Best practices

- **Keep pinning on.** It helped every workload we measured; turn it off only when the job cannot lock enough host memory for its offloaded buffers. Pinning has an upfront cost: allocating a pinned buffer faults in and registers every page, so it pays off for buffers reused step after step, as offloaded buffers are. For a one-off transfer of a large buffer, that setup can outweigh the faster copy.
- **Bind each rank to its accelerator's NUMA node.** On the H200, with pinned memory and threads set, binding cores was enough. If pinning is not an option, use DeepSpeed's launcher with core binding turned on, which binds each rank's memory as well as its cores; binding cores alone is not enough for pageable memory. If your accelerator does not report its NUMA node, find the node each card is attached to and bind each rank to it yourself.
- **Give a CPU optimizer all the cores its rank owns.**
- **Measure on your own host, against a bound baseline.** Results do not transfer between machines.
- **Don't count on huge pages or a different pinning backend for speed.** On the H200, huge pages changed step time by at most 4%, and the two backends tied. On the Ascend 910B3, an earlier 4K-dense sweep (not the current rows) found that 2 MiB pages shorten the pageable arm but cannot replace pinning; the sweep did not cover the current Qwen3.5 2K row. Use huge pages only where pinning is not an option.

## Conclusion

CPU offload buys capacity with host memory, and three host-side settings decide how much speed that capacity costs. Pinning is the biggest single lever when the step is dominated by copies: against a bound pageable baseline, it made DeepSpeed ZeRO CPU offload 2.73× to 2.78× faster on one H200, and our saved-activation offload recipe up to 3.79× faster on one H200 and 2.57× on eight. When the CPU computes, as with an offloaded optimizer, CPU threads matter as much, and the three settings together made an 8-GPU optimizer-offload step 2.86× to 2.97× faster than an untuned launch. Keep pinning on where it is measured to help, bind each rank to its accelerator's NUMA node, and give the CPU optimizer its cores.

As future work, we plan to extend this study to machines where the CPU and accelerator share a coherent chip-to-chip (C2C) link instead of PCIe, such as NVIDIA Grace Hopper and Grace Blackwell. There, the accelerator can access host memory over that link, including pageable memory, and accelerator memory can appear as its own NUMA node. Whether pinning, NUMA placement, and CPU threads play the same roles there is an open question.

The benchmarks, the settings for each framework, and the commands to reproduce every result are in [DeepSpeedExamples `benchmarks/cpu_offload`](https://github.com/sfc-gh-truwase/DeepSpeedExamples/tree/tjruwase/pin-memory-experiments/benchmarks/cpu_offload). <!-- TODO: switch to deepspeedai/DeepSpeedExamples master. -->

## Contributors

<!-- TODO: contributor list (DeepSpeed, Snowflake, Intel, Huawei Ascend). -->
