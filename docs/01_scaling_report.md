# Multi-Node Scaling Report (8 -> 32 -> 64+ GPUs)

> Fill this table strictly with measured runs from `rl/dual_monitor.py` (`summarize_scaling_efficiency`).

## 1. Resource Split & Topology Design

| Scale | Total GPUs | Rollout + Trainer GPUs | Dedicated Sandbox Eval GPUs | Interconnect | Batch Size (Prompts × Group N) |
|---|---:|---:|---:|---|---|
| Stage 1 Baseline | 8 | 6 (1 node, colocated) | 2 (pinned local pool) | Intra-node NVLink | 32 × 8 = 256 |
| Stage 2 Mid-Scale | 32 | 24 (3 nodes × 8) | 8 (1 node × 8 Ray actors) | NVLink + EFA/RDMA | 128 × 8 = 1,024 |
| Stage 2 Large-Scale | 64 | 48 (6 nodes × 8) | 16 (2 nodes × 8 Ray actors) | NVLink + EFA/RDMA | 256 × 8 = 2,048 |

### Why Dedicate Physical GPUs Exclusively to Sandbox Evaluation?
1. **Zero Timing Contamination**: Sharing a GPU between vLLM rollout and Triton benchmarking adds 15%–60% latency noise, corrupting GRPO relative advantages within a group.
2. **Fault Isolation**: Untrusted generated kernels frequently trigger CUDA illegal memory access (IMA), hangs, or OOMs. Isolating each eval inside a dedicated Ray actor + child subprocess lets the pool auto-recycle wedged workers without crashing the 48-GPU FSDP trainer.
3. **Eliminating Sync Straggler Bubbles**: Sizing the Ray eval pool proportionally (`~25%` of total GPUs) keeps `queue_wait_p95_ms` flat as prompt batch size scales 8×.

## 2. Verified Stage 1A Sandbox Throughput & Roofline Sanity Check (`8×H100 80GB HBM3`)

Measured with isolated subprocess workers (5 hidden-seed correctness checks + 32 MB L2 cache flush + CUDA Event/wall-clock cross-check):
- **Unit + Subprocess Suite**: `20/20` passed (`3.61 s`).
- **12 Benchmark Families**: `12/12` passed (`ok=True`, `timing_consistent=True`, median timing jitter `0.08%–0.51%` on single-GPU kernels).
- **Triton Fused SwiGLU Verification**: `0.7616 ms -> 0.1217 ms` (**`6.26×` verified speedup**, `2,481.5 GB/s` achieved HBM bandwidth vs `396.4 GB/s` eager, peak VRAM `1,760 MB -> 1,280 MB`, `max_abs_diff=2.38e-7`).
- **8-GPU Dedicated Sandbox Pool Stress (`32` concurrent evals)**: `32/32` passed in `17.0 s` (**`112.97 evals/min`**, `eval_p50=4.11 s`, `eval_p95=4.95 s`, `0` timeouts, `0` OOMs).
  - *Implication for Big-GPU Scaling*: Each isolated GPU delivers `~14.1 evals/min`. A single-node 2-GPU eval slice (`~28 evals/min`) quickly becomes the bottleneck under large multi-turn GRPO groups, directly motivating decoupling **8–16 dedicated Ray eval GPUs** on 32–64 GPU clusters (`~113–226 evals/min`).

## 3. Measured End-to-End RL Scaling Table

| Scale (Config) | GPUs (Train+Eval) | Model | Steps | Avg Turns | Total Evals (Dedup) | Steady Step (s) | Actor MFU | Queue Wait P95 | Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1B Smoke (`v4`) | 8 (4+4) | `Qwen2.5-7B` | 3 | 3.83 | 1,016 (8.6%) | 256.5 s | 34.3% | 65.6 s | Verified (`0` timeouts) |
| Wave 1 `A1_single_turn` | 8 (4+4) | `Qwen2.5-7B` | **60** | 1.00 | 7,400 (82.1%) | **39.9 s** | **35.4%** | 0.0 s | `COMPLETED` (1 timeout) |
| Wave 1 `A2_multi_turn` | 8 (4+4) | `Qwen2.5-7B` | **60** | 1.00 | 15,162 (55.1%) | 160.2 s | 34.4% | 0.0 s | `COMPLETED` (2 timeouts) |
| **Wave 1 `B1_speedup_only`** | 8 (4+4) | `Qwen2.5-7B` | **60** | **3.79** | **29,323 (68.6%)** | **188.4 s** | **35.0%** | **17.0 s** | **`COMPLETED` (`0` timeouts, `2.03×` val speedup)** |
| Wave 1 `B2_hacking_strict` | 8 (4+4) | `Qwen2.5-7B` | **60** | 1.00 | 16,133 (59.3%) | 181.8 s | 34.3% | 0.0 s | `COMPLETED` (12 timeouts) |
| Wave 1 `S1_qwen3_8b` | 8 (4+4) | `Qwen3-8B` | 3 | 0.50 | 364 (37.6%) | 267.9 s | 28.5% | 7.6 s | `COMPLETED` (`6.65×` `@triton.jit`, `<think>` truncated) |
| Wave 1 `S2_qwen25_14b` | 8 (4+4) | `Qwen2.5-14B` | 3 | 3.92 | 1,405 (6.3%) | **604.7 s** | 21.2% | **106.0 s** | `COMPLETED` (4-GPU sandbox saturated -> motivates 8–16 GPU Ray eval pool) |
| **Wave 2 `W2_qwen3_8b_explore`** | 8 (4+4) | `Qwen3-8B` (no-think) | **60** | **4.00** | **31,203 (57.6%)** | **305.9 s** | **30.5%** | **55.2 s** | **`COMPLETED` (`2.42×` val speedup, `6.57×` `@triton.jit`, 9 timeouts)** |
| Wave 2 `W2_qwen7b_explore` | 8 (4+4) | `Qwen2.5-7B` | 60 | 3.96 | 2,211 (5.0%) | 81.0 s | 35.1% | 17.2 s | `COMPLETED` (exposed `INC-07` spoof -> fixed & 24/24 blocked) |
| **Stage 2 Multi-Node (`16 GPU`, `2×8 H100 RDMA`)** | **16 (8+8)** | **`Qwen2.5-14B`** | **3** | Multi-turn (max 4) | **1,667 (3.0%)** | **427.7 s** | **32.6%–33.4%** | **145.3 s** | **`COMPLETED` (`35m 51s`, `0` crashes, `bsz=32`/256 rollouts, `Pass@1 0%→8.3%`, `executed_triton 91.7%`)** |
| Stage 2 Mid-Scale (`32 GPU`) | 32 (24+8) | `Qwen2.5-14B` | 60 | _Pending_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Ready (multi-node RDMA configs verified) |
| Stage 2 Large-Scale (`64 GPU`) | 64 (48+16) | `Qwen2.5-14B` | 60 | _Pending_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Ready (multi-node RDMA configs verified) |

### Quantitative Proof of Sandbox Pool Bottleneck at Larger Scale (`S2_qwen25_14b` vs `B1`)
- During early exploration (`dedup_rate = 6.3%` in `S2_qwen25_14b`, `3.92` turns/prompt), 4 dedicated eval GPUs (`~56 evals/min`) saturated completely, pushing **`queue_wait_p95 = 106.0 s`** and step time to **`604.7 s`** (`Actor MFU` dropped to `21.2%`).
- Once policy convergence raised LRU/single-flight deduplication to `68.6%` (`B1_speedup_only`), the same 4 eval GPUs sustained **`29,323` total evals** with `0` timeouts, `queue_wait_p95 = 17.0 s`, `188.4 s/step`, and `35.0%` Actor MFU.
- **Verified 8-GPU → 16-GPU Multi-Node Scaling (`S2_qwen25_14b` vs 16-GPU Multi-Node)**: Moving `Qwen2.5-14B-Instruct` from 1×8 H100 (`4+4`, `TRAIN_BATCH_SIZE=16`, `128` rollouts/step, `604.7 s/step`, `21.2%` Actor MFU) to 2×8 H100 RDMA (`8 train + 8 dedicated Ray eval GPUs`, `TRAIN_BATCH_SIZE=32`, `256` rollouts/step) **cut steady step time by `29.3%` (`604.7 s → 427.7 s`) while doubling batch size**—delivering **`2.83×` rollout throughput** (`~0.60` vs `0.21` rollouts/s) and raising Actor MFU by **`+11.8pp` (`21.2% → 32.6%–33.4%`)** with zero crashes and clean Ray shutdown (`35m 51s` wall time).
  - *3-Step Validation Signal (16-GPU Multi-Node)*: `compile_ok` `12.5% → 29.2%`, `Pass@1` `0.0% → 8.3%`, `speedup` `0.00× → 0.50×` (including `fast@2.0x = 4.17%`), `hacking_attempt` `4.17% → 0.0%`, `executed_triton_kernel = 91.7%`.
  - *8-GPU Ray Sandbox Pool Telemetry*: `1,667` total requests (`1,617` GPU evals, `3.0%` dedup at early exploration), `52.44 evals/min`, `eval_p50 = 5.89 s`, `eval_p95 = 7.39 s`, `queue_wait_p95 = 145.3 s`, `2` timeouts, `1` OOM.
- Scaling further to **32–64 GPUs** (`24+8` / `48+16`) builds directly on this verified multi-node Ray + RDMA topology.

## 4. Bottleneck Profiling Checklist
- [ ] Capture PyTorch Profiler / Nsight timeline on 32-GPU run and record Rollout vs Eval vs Train vs Weight-Sync fractions.
- [ ] Measure `sandbox_pool /stats` queue saturation under 1,024 and 2,048 concurrent rollouts.
- [ ] Measure multi-node weight sync latency over EFA/RDMA vs TCP fallback.
- [ ] Measure impact of Triton compilation cache warmup (`TRITON_CACHE_DIR` on local `/mnt` NVMe) on step 1–10 latency.
