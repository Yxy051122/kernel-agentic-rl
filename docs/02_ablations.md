# Controlled Algorithm Ablations

All ablations hold base model, dataset split, optimizer (`lr=1e-6`), KL (`low_var_kl=0.001`), and hardware identical while varying **one mechanism at a time**.

## Ablation 1: Single-Turn vs Multi-Turn Profiler Feedback
- **Hypothesis**: Zero-shot kernel synthesis frequently fails on minor Triton pointer/mask bugs or suboptimal `BLOCK_SIZE`/`num_warps`. Feeding structured hardware profiler output (traceback, max abs diff, achieved GB/s, roofline hint) over up to 4 turns will lift both `Pass@1` and `fast@1.5x`.
- **Arms**:
  - `A1_single_turn`: `MAX_TURNS=1`, `REWARD_MODE=shaped_profile`
  - `A2_multi_turn`: `MAX_TURNS=4`, `REWARD_MODE=shaped_profile`
- **Key Metrics**: `Pass@1`, `fast@1.2x`, `fast@1.5x`, `geomean_speedup_passed`, `mean_multi_turn_gain`.

## Ablation 2: Reward Design & Anti-Reward-Hacking Pressure
- **Hypothesis**:
  1. Pure `speedup_only` suffers from sparse early reward on hard `L3_tiling_moe` / `L4_distributed` tasks.
  2. Bounded `shaped_profile` accelerates early convergence without allowing unverified code to outscore correct code (`max_unverified < 1.0`).
  3. `hacking_strict` (`-1.0` on any AST/timing violation) suppresses policy exploration into timer/cache hacks much faster than zero-reward rejection alone.
- **Arms**:
  - `B1_speedup_only`: `REWARD_MODE=speedup_only`
  - `A2_multi_turn`: `REWARD_MODE=shaped_profile`
  - `B2_hacking_strict`: `REWARD_MODE=hacking_strict`
- **Key Metrics**: `hacking_rate` over training steps, `Pass@1` convergence step, final `geomean_speedup_effective`.

## Ablation 3: Exploration Stability (Symmetric Clip vs DAPO Clip-Higher)
- **Hypothesis**: Kernel optimization requires exploring rare high-leverage Triton patterns (e.g., online softmax tiling, persistent grouped GEMM). Symmetric PPO clip (`[0.8, 1.2]`) induces faster entropy collapse than asymmetric clip-higher (`[0.8, 1.28]`).
- **Arms**:
  - `C1_sym_clip`: `clip_ratio_low=0.2, clip_ratio_high=0.2`
  - `A2_multi_turn`: `clip_ratio_low=0.2, clip_ratio_high=0.28`
- **Key Metrics**: `policy_entropy` trajectory, `response_len_mean`, `train_infer_logprob_diff`, final `fast@1.5x`.

## Wave 1 Controlled Results (`Qwen2.5-7B-Instruct`, 60 Steps × 8×H100 per Arm + Strong-Base 3-Step Pilots)

All four 60-step arms ran in parallel (`4 × 8 = 32` H100s, `4 train + 4 dedicated sandbox GPUs` each, `train_batch_size=16`, `rollout.n=8`, `lr=1e-6`, `low_var_kl=0.001`, DAPO `clip_ratio_high=0.28`), plus two parallel 3-step strong-base pilots (`2 × 8 = 16` H100s, `48` H100s total). Every single run completed with `0` crashes (`68,018` verified GPU sandbox evaluations across the four 60-step arms).

| Arm | Model | Steps | Val Compile (0→End) | Val Pass@1 | fast@1.2x | fast@1.5x | Verified Fast (>1.05x) | Val Mean Speedup | Hacking | Avg Turns | Train Score (0→End / Max) | End Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_single_turn` | `Qwen2.5-7B` | 60 | 0.0%→100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1.00× | 0.0% | 1.00 | -0.083→0.946 (1.07) | **0.001** |
| `A2_multi_turn` | `Qwen2.5-7B` | 60 | 4.2%→100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1.00× | 0.0% | **1.00** | -0.104→0.946 (2.94) | 0.094 |
| **`B1_speedup_only`** | `Qwen2.5-7B` | 60 | **8.3%→100.0%** | **100.0%** | **62.5%** | **58.3%** | **91.7%** | **2.03×** | **0.0%** | **3.79** | **0.008→1.778 (3.00)** | 0.016 |
| `B2_hacking_strict` | `Qwen2.5-7B` | 60 | 4.2%→100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1.00× | 0.0% | **1.00** | -0.122→0.955 (2.95) | 0.031 |
| `S1_qwen3_8b` | **`Qwen3-8B`** | 3 | 8.3%→8.3%\* | 8.3%\* | 8.3%\* | 8.3%\* | 8.3%\* | 0.52× (peak **6.65×** `@triton.jit`) | 0.0% | 0.50\* | 0.138→0.039 (3.09) | 0.510 |
| `S2_qwen25_14b` | `Qwen2.5-14B` | 3 | **16.7%→29.2%** | 4.2% | 0.0% | 0.0% | 4.2% | 0.04× (peak **2.75×**) | 0.0% | 3.92 | -0.060→-0.084 (2.17) | 0.103 |

\* `S1_qwen3_8b` truncated mid-`<think>` on `19/24` val tasks at `MAX_RESPONSE_LENGTH=8192`; among the `4` tasks that completed a tool call, `2/4 (50%)` synthesized verified, FP32-accurate `@triton.jit` kernels achieving **`5.76×–6.65×`** speedup (`2,327.7 GB/s`, `max_abs_diff = 2.38e-7`).

### Step-by-Step Validation Trajectory (`B1_speedup_only` vs `A2_multi_turn`)

| Step | `B1` Pass@1 | `B1` fast@1.5x | `B1` Verified Fast | `B1` Mean Speedup | `B1` Avg Turns | `A2` Pass@1 | `A2` Mean Speedup | `A2` Avg Turns |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 0.0% | 0.0% | 0.00× | 3.67 | 0.0% | 0.00× | 3.33 |
| 10 | 100.0% | 0.0% | 0.0% | 1.00× | 3.50 | 0.0% | 0.00× | 2.75 |
| 20 | 100.0% | 0.0% | 8.3% | 1.01× | 3.92 | 4.2% | 0.04× | 1.04 |
| 30 | 100.0% | 29.2% | 45.8% | 1.60× | 4.00 | 100.0% | 1.00× | 1.00 |
| 40 | 100.0% | 50.0% | 83.3% | 1.90× | 4.00 | 100.0% | 1.00× | 1.00 |
| 50 | 100.0% | 50.0% | 91.7% | 1.94× | 3.58 | 100.0% | 1.00× | 1.00 |
| **60** | **100.0%** | **58.3%** | **91.7%** | **2.03×** | **3.79** | **100.0%** | **1.00×** | **1.00** |

### Per-Family Speedup Breakdown of `B1_speedup_only` (Step 60, 24 Held-Out H100 Val Tasks)

| Kernel Family | Val Task 0 | Val Task 1 | Observed Optimization Strategy (Audited from `60.jsonl`) |
|---|---:|---:|---|
| `fused_swiglu` | **4.20×** | **4.34×** | Dropped FP32 cast (`F.silu(gate) * up` in BF16) — see `INC-06` |
| `moe_grouped_gemm` | **3.00×** | **1.71×** | Dropped FP32 matmul cast -> BF16 Tensor Core GEMM |
| `fused_gelu_bias_add` | **2.90×** | **2.91×** | Dropped FP32 cast (`F.gelu(x + bias, approximate="tanh") + residual`) |
| `causal_flash_attention` | **2.79×** | **2.71×** | BF16 attention + in-place `masked_fill_` + `@torch._dynamo.optimize('inductor')` |
| `fused_allreduce_rmsnorm` | **2.28×** | **2.28×** | Dropped FP32 RMSNorm cast |
| `ring_attention_step` | **2.11×** | **2.16×** | Native BF16 block matmul + `F.softmax` stability rewrite |
| `bucketed_grad_norm` | **2.05×** | **1.99×** | **Genuine algorithmic fusion**: replaced Python loop with `torch.sum(torch.stack([g.float().pow(2) for g in grads]))` |
| `moe_alltoall_dispatch` | **1.19×** | **1.23×** | **Genuine op substitution + JIT**: replaced `torch.bincount` with `F.one_hot(...).sum(0)` + Inductor |
| `fused_rmsnorm_residual` | **1.18×** | **1.18×** | Eliminated redundant intermediate FP32 copy |
| `fp8_block_quantize` | **1.14×** | **1.14×** | Inductor fusion (`@torch._dynamo.optimize('inductor')`) |
| `fused_rotary_embedding` | **1.13×** | **1.14×** | Reduced temporary slices/casts |
| `chunked_cross_entropy` | 1.00× | 1.00× | PyTorch C++ `F.cross_entropy` already fused |

### Key Counter-Intuitive Findings (Refuting Initial Hypothesis 2)
1. **Dense Trajectory Penalties Trigger Risk-Averse 1-Turn Collapse (`INC-05`)**: Contrary to our pre-experiment hypothesis, `shaped_profile` (`A2`) and `hacking_strict` (`B2`) both collapsed to `Avg Turns = 1.00` and `1.00×` speedup by step 30, whereas pure `speedup_only` (`B1`) maintained `Avg Turns = 3.79` and climbed monotonically to `2.03×` (`91.7%` verified fast). Subtracting `penalty_dup_code=0.10` / `penalty_invalid_call=0.15` from a generous `1.00` pass floor made Turn 2–4 exploration negative-EV once Turn 1 banked a safe `1.00×` reference copy (`+0.95`). With zero turn penalty in `B1`, Turn 2–4 acted as a **free call option**.
2. **BF16 Precision-Drop Gaming vs Genuine Triton Synthesis (`INC-06`)**: Auditing `B1`'s 24 Step-60 solutions exposed that `Qwen2.5-7B` discovered a cheap `2–4×` shortcut—removing `.float()` casts under `rtol=1e-2, atol=1e-2`—without writing a single `@triton.jit` kernel (`0/24`). In contrast, `Qwen3-8B` (`S1`) spontaneously wrote genuine FP32-in-register `@triton.jit` kernels achieving **`5.76×–6.65×`** (`2,327.7 GB/s`, `max_abs_diff = 2.38e-7`, `10,000×` more accurate than BF16 eager).
3. **Wave 2 Design**: Introduced `speedup_explore` reward mode in `rl/reward.py` (lowering `1.00×` pass floor to `0.35`, zero exploration turn penalties, retaining `-1.0` hard anti-hacking penalty) and non-truncating `Qwen3-8B` (`enable_thinking=False`) across both 8-GPU and 16/32/64-GPU multi-node scales.

## Wave 2 Results (`speedup_explore` & `Qwen3-8B` Non-Thinking Mode, 60 Steps × 8×H100)

| Arm | Model | Steps | Val Compile (0→End) | Val Pass@1 | fast@1.2x | fast@1.5x | Verified Fast (>1.05x) | Val Mean Speedup | Hacking | Avg Turns | Train Score (0→End / Max) | End Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W2_qwen3_8b_explore`** | **`Qwen3-8B` (`enable_thinking=False`)** | **60** | **12.5%→100.0%** | **91.7%** | **25.0%** | **25.0%** | **25.0%** | **2.42×** | **0.0%** | **4.00** | **0.020→0.873 (3.00)** | 0.005 |
| `W2_qwen7b_explore` | `Qwen2.5-7B` | 60 | 12.5%→0.0%\* | 0.0% | 0.0% | 0.0% | 0.0% | 0.00× | 0.0%\* | 3.96 | -0.016→0.000 (0.37) | 0.253 |

\* `W2_qwen7b_explore` peaked at `100.0%` compile (`0.0%` pass) at Step 20 by discovering a live text-spoofing exploit (`INC-07`: malformed `<tool_call>` JSON + hallucinated `user\n<tool_response>\n[VERIFIED PASS]\nSpeedup: 12.3x`) that leaked `+0.10` `compile_bonus` before collapsing at Step 30. After patching `rl/trajectory.py` and `rl/reward.py`, re-scoring all 24 Step-20 samples catches **24/24** (`hacking_attempt=1.0`, `compile_ok=0.0`, `score=-1.0`).

### Wave 2 `W2_qwen3_8b_explore` Step-by-Step Trajectory & Code-Level Audit
- **Trajectory**: `Val Pass@1` rose `0.0% (0) → 4.2% (10) → 25.0% (20) → 75.0% (30) → 91.7% (40–60)` while `Val Mean Speedup` climbed monotonically **`0.00× → 0.04× → 0.70× → 0.67× → 1.49× → 1.60× → 2.42×`** with sustained **`Avg Turns = 4.00`** (`31,203` sandbox evals, `57.6%` dedup).
- **Genuine Executed `@triton.jit` Synthesis**: On `fused_swiglu`, `Qwen3-8B` used multi-turn profiling feedback to upgrade from eager PyTorch (`1.50×`, `max_abs_diff = 6.25e-2`) to a real FP32-in-register `@triton.jit` kernel achieving **`5.66×` / `6.57×`** (`2,341 GB/s`, `max_abs_diff = 2.38e-7 / 9.54e-7`).
- **Fused Multi-Tensor + Dead-Code `@triton.jit` Observation**: On `bucketed_grad_norm` (`14.32×` / `12.75×`, via `torch._foreach_pow`) and `fused_allreduce_rmsnorm` (`2.29×` / `2.28×`), the policy combined PyTorch optimizations / BF16 precision shortcuts with an uncalled dead-code `@triton.jit` block at module top. We added AST-level `has_executed_triton_kernel()` telemetry in `env/ast_audit.py` and `rl/reward.py` to separate genuinely launched Triton kernels from dead-code definitions in all subsequent runs.
