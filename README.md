# KernelRSI-RL: Multi-Turn Agentic RL for GPU Kernel & Distributed Communication Optimization

> **Status**: End-to-end verified on **8×H100 (single-node)** and **16×H100 (2×8 multi-node RDMA + dedicated Ray sandbox pool)**. Completed 12-family benchmark suite (180 tasks), 4-layer anti-reward-hacking verifier, `verl` multi-turn GRPO harness, Wave 1 controlled reward/horizon ablations (`4 × 60` steps + `2` strong-base pilots, `68,018` sandbox evals), Wave 2 `Qwen3-8B` Triton synthesis (`60` steps, `31,203` evals), and Stage 2 16-GPU multi-node `Qwen2.5-14B` validation. Stage 2 32/64-GPU full 60-step scaling runs are ready to launch.

## Headline Results (Verified on H100 80GB HBM3)

| Experiment / Stage | Scale (Train + Eval GPUs) | Base Model | Steps | Val Pass@1 | fast@1.5x | Val Mean Speedup | Peak Verified Kernel | Avg Turns | Key Finding |
|---|---:|---|---:|---:|---:|---:|---|---:|---|
| Stage 1A Sandbox Stress | 8 (0+8) | Reference + Triton | — | 100% (12/12) | — | — | **`6.26×`** SwiGLU (`2,481.5 GB/s`) | — | `112.97 evals/min` (`32/32`, `0` timeouts/OOMs) |
| Wave 1 `A1_single_turn` | 8 (4+4) | `Qwen2.5-7B` | 60 | 100.0% | 0.0% | `1.00×` | — | 1.00 | Fast convergence (`39.9 s/step`), zero optimization |
| Wave 1 `A2_multi_turn` / `B2` | 8 (4+4) | `Qwen2.5-7B` | 60 | 100.0% | 0.0% | `1.00×` | — | **1.00** | Dense turn penalties induced risk-averse 1-turn collapse (`INC-05`) |
| **Wave 1 `B1_speedup_only`** | 8 (4+4) | `Qwen2.5-7B` | 60 | **100.0%** | **58.3%** | **`2.03×`** | `4.34×` SwiGLU / `2.05×` grad norm | **3.79** | Zero turn penalty preserved multi-turn exploration (`29,323` evals, `0` timeouts) |
| **Wave 2 `W2_qwen3_8b_explore`** | 8 (4+4) | **`Qwen3-8B`** (no-think) | 60 | **91.7%** | **25.0%** | **`2.42×`** | **`6.57×`** `@triton.jit` SwiGLU (`2,341 GB/s`, `2.38e-7` err) & **`14.32×`** `bucketed_grad_norm` | **4.00** | `speedup_explore` reward + non-thinking mode synthesized genuine FP32-accurate Triton kernels |
| Wave 2 `W2_qwen7b_explore` | 8 (4+4) | `Qwen2.5-7B` | 60 | 0.0% | 0.0% | `0.00×` | Blocked (`INC-07`) | 3.96 | Caught live text receipt-spoofing exploit → patched & verified **24/24** blocked (`score=-1.0`) |
| **Stage 2 Multi-Node 16-GPU** | **16 (8+8)** | **`Qwen2.5-14B`** | 3 (smoke) | `0.0%→8.3%` (`fast@2.0x` `4.2%`) | — | `0.00×→0.50×` | `91.7%` executed Triton | Multi-turn | **2× larger batch** (`256` rollouts/step) ran **29.3% faster** (`427.7 s` vs `604.7 s`) = **`2.83×` rollout throughput**, Actor MFU `21.2% → 33.0%`, `0` crashes |

See [`docs/01_scaling_report.md`](docs/01_scaling_report.md), [`docs/02_ablations.md`](docs/02_ablations.md), and [`docs/03_postmortem.md`](docs/03_postmortem.md) for complete step-by-step tables, per-family audits, and 8 live cluster incident postmortems (`INC-01` – `INC-08`).

## Why This Project?

Most open Agentic RL projects focus on math or text retrieval on 4–8 GPUs. Training a policy to optimize **real Triton/CUDA kernels and multi-GPU distributed communication primitives** via closed-loop hardware profiling creates a genuine **Algo + Systems moat**:

1. **Verifiable Multi-Turn Hardware Environment**: The policy iteratively writes code → compiles and verifies against 5 hidden random seeds → receives real GPU telemetry (baseline/candidate ms, speedup, achieved HBM GB/s, TFLOP/s, peak VRAM, roofline bottleneck hint) → refines across up to 4 turns.
2. **4-Layer Anti-Reward-Hacking Verifier**:
   - **L0 Static AST Audit (`env/ast_audit.py`)**: Blocks `torch.cuda.Event`/`time.*` monkey-patching, `lru_cache`/global output memoization, subprocess/socket/fs escapes, unsynchronized background streams, and distinguishes genuinely executed `@triton.jit` kernels from dead-code definitions (`has_executed_triton_kernel()`).
   - **L1 Hidden-Seed Numerical Verification**: Checks shape, dtype, device, finiteness, and `allclose` on 5 fresh random seeds inside an isolated subprocess.
   - **L2 Anti-Async Timing**: Warmup + 32 MB L2 cache flush between repeats + CUDA Event timing cross-checked against synchronized wall-clock time + IQR jitter measurement.
   - **L3 HMAC-SHA256 Signed Receipts**: Prevents text-level receipt spoofing during RL reward scoring (battle-tested against a live RL-discovered spoofing exploit in `INC-07`, blocking 24/24 attacks).
3. **Big-GPU Decoupled Sandbox Pool (`env/sandbox_pool.py`)**: Dedicated physical GPUs pinned 1-actor-per-GPU via Ray (`@ray.remote(num_gpus=1)`), paired with single-flight + LRU code deduplication (up to `68.6%` cache hit rate), eliminating cross-job timing interference and enabling scaling from **8 GPUs → 16 GPUs → 32/64+ GPUs**.
4. **Dual-Track Evaluation (`rl/dual_monitor.py`)**: Every RL step logs both **Algorithm Track** (reward, pass@1, fast@1.2x/1.5x/2.0x, geomean speedup, entropy, KL, train-infer logprob diff, hacking rate) and **System Track** (rollout / sandbox eval / train / weight-sync breakdown, straggler bubble %, queue wait P95, MFU, scaling efficiency).

## Benchmark Suite (12 Families: 120 Train / 24 Val / 36 Test)

| Category | Difficulty | Families |
|---|---|---|
| Single-GPU Fused Ops | `L1_memory` | `fused_rmsnorm_residual`, `fused_swiglu`, `fused_gelu_bias_add` |
| Single-GPU Fused Ops | `L2_fusion` | `fused_rotary_embedding`, `chunked_cross_entropy`, `fp8_block_quantize` |
| Single-GPU Tiling / MoE | `L3_tiling_moe` | `causal_flash_attention`, `moe_grouped_gemm` |
| Multi-GPU / Distributed | `L4_distributed` | `bucketed_grad_norm`, `fused_allreduce_rmsnorm`, `moe_alltoall_dispatch`, `ring_attention_step` |

Train, validation, and test splits use **strictly non-overlapping tensor shapes and larger sequence/expert scales on test** to measure real shape generalization rather than memorization.

## Repository Layout

```text
kernel-agentic-rl/
├── LICENSE
├── README.md
├── docs/
│   ├── 01_scaling_report.md      # 8 -> 16 -> 32 -> 64+ GPU scaling measurements & bottleneck analysis
│   ├── 02_ablations.md           # Controlled Wave 1 & Wave 2 algorithm ablations & code audits
│   └── 03_postmortem.md          # Anti-hacking threat model & 8 live cluster incident postmortems
├── env/
│   ├── tasks.py                  # 12 GPU & distributed benchmark families (180 tasks total)
│   ├── ast_audit.py              # L0 static anti-reward-hacking AST verifier + executed Triton check
│   ├── sandbox_worker.py         # Isolated subprocess verifier, L2-flush benchmarker & profiler
│   ├── sandbox_pool.py           # High-concurrency HTTP + Ray 1-GPU-per-actor pool (LRU + single-flight)
│   └── prepare_dataset.py        # Exports verl-compatible train/val/test JSONL & Parquet
├── rl/
│   ├── kernel_tool.py            # Native verl v0.10 BaseTool (`profile_kernel`)
│   ├── trajectory.py             # Multi-turn Hermes trajectory parser, spoof detector & attribution
│   ├── reward.py                 # 4 reward modes (`speedup_only`, `shaped_profile`, `hacking_strict`, `speedup_explore`)
│   └── dual_monitor.py           # Dual-track (Algo + System) logger & scaling analyzer
├── configs/
│   ├── tool_kernel_sandbox.yaml  # verl ToolAgentLoop tool registration
│   ├── grpo_8gpu_baseline.sh     # Stage 1: 8-GPU single-node baseline (4 train + 4 eval GPUs)
│   ├── grpo_32gpu_multinode.sh   # Stage 2: 16/32/64-GPU multi-node Ray sandbox + verl GRPO
│   └── ablations.sh              # Controlled ablation launcher
├── eval/
│   ├── benchmark_eval.py         # Pass@1, fast@p, geomean speedup, attribution report
│   ├── collect_wave.py           # Aggregates multi-arm verl JSONL + sandbox telemetry
│   ├── plot_dual_track.py        # Dual-track algorithm & system curve plotter
│   └── stage1_gpu_smoke.py       # 12-family + Triton SwiGLU + 32-way pool stress check
├── patches/
│   └── README.md                 # Upstream framework PR & patch log
└── tests/                        # 33 unit, concurrency & anti-hacking regression tests
```

## Quick Start

```bash
# 1. Run local unit, concurrency & anti-hacking tests (works on CPU/Mac or GPU)
pytest tests -v

# 2. Export verl datasets (JSONL + Parquet)
python3 -m env.prepare_dataset --out-dir data --dtype bfloat16 --repeat-train 8

# 3. Start dedicated isolated GPU sandbox pool (e.g. on GPUs 4,5,6,7)
python3 -m env.sandbox_pool --host 0.0.0.0 --port 8790 --backend local --gpus 4,5,6,7

# 4. Run Stage 1 8-GPU GRPO baseline
REWARD_MODE=speedup_explore MAX_TURNS=4 bash configs/grpo_8gpu_baseline.sh

# 5. Run Stage 2 multi-node 16/32/64-GPU GRPO with Ray sandbox pool
TRAIN_NNODES=3 NUM_SANDBOX_GPUS=8 bash configs/grpo_32gpu_multinode.sh

# 6. Evaluate & generate Markdown report
python3 -m eval.benchmark_eval --run baseline=outputs/eval_base.jsonl --run rl=outputs/eval_rl.jsonl --out-md docs/eval_summary.md
```
