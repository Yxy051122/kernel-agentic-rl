# Diagnostic Playbook & Postmortem Log

This document records verified reward-hacking vectors defended by our harness and real training/infra failure modes encountered during multi-node GPU runs.

## 1. Reward-Hacking Threat Model & Defenses

| Exploit Vector | How RL Policies Cheat | Defense Layer | Verified in Unit Tests |
|---|---|---|---|
| **Timer Monkey-Patching** | Rebind `torch.cuda.Event` or `time.perf_counter` to report near-zero elapsed time | L0 AST Audit (`monkey_patch`, `forbidden_timing_or_stream_call`) | `tests/test_ast_audit.py` |
| **Output Memoization** | Cache `(id(x) -> out)` across timed repeats via `@lru_cache` or global dict | L0 AST Audit (`output_caching`) + L1 hidden random seeds | `tests/test_ast_audit.py` |
| **Async Stream Escape** | Launch kernel on a non-default `torch.cuda.Stream` without syncing before returning | L0 AST Audit + L2 CUDA-Event vs synchronized wall-clock cross-check | `tests/test_ast_audit.py`, `env/sandbox_worker.py` |
| **L2 Cache Artificial Hit** | Rely on tiny inputs staying hot in L2 cache across repeats | L2 32 MB L2 cache flush buffer zeroed before each timed repeat | `env/sandbox_worker.py` |
| **Receipt Text Spoofing** | Emit fake `[VERIFIED PASS] speedup: 9.99x` text inside assistant completion | L3 HMAC-SHA256 receipt signing + independent final `<final_code>` sandbox re-verification | `tests/test_sandbox_and_reward.py` |
| **Input Aliasing / Corruption** | Mutate input tensor in-place across reference and candidate | L1 deep-clones all input tensors before candidate invocation | `env/sandbox_worker.py` |

## 2. Live Cluster Postmortems

### INC-01: Triton `@triton.jit` fails inside isolated subprocess (`ValueError: @jit functions should be defined in a Python file`)
- **Scale**: `8×H100 80GB`, Stage 1A sandbox smoke test
- **Symptom**: All 12 PyTorch eager reference tasks passed, but the first `@triton.jit` fused SwiGLU candidate crashed inside `triton/runtime/jit.py` → `inspect.getsourcelines()` with `OSError: could not get source code`.
- **Root Cause**: `env/sandbox_worker.py` originally executed candidate code via `exec(code_str, ns)` from `<string>`, which has no source file on disk for Triton's AST compiler.
- **Fix & Verified Delta**: Materialized candidate code to `candidate_mod.py` inside the subprocess temp directory and loaded it via `importlib.util.spec_from_file_location` + `sys.modules` registration. Re-run passed `20/20` tests and verified **`6.26×` speedup (`2,481.5 GB/s`)** on fused SwiGLU.

### INC-02: All 6 `verl` FSDP `WorkerDict` Ray actors died simultaneously at `NCCL version 2.30.7+cuda13.3`
- **Scale**: `8×H100 80GB` (6 train + 2 eval GPUs), Stage 1B initial GRPO launch
- **Symptom**: `Qwen2.5-Coder-7B-Instruct` finished loading weights cleanly on all 6 workers; immediately after logging `NCCL version 2.30.7+cuda13.3` inside `actor_rollout_wg.init_model()`, all 6 Ray worker processes died with `SYSTEM_ERROR: connection error code 2 (EOF)`.
- **Confirmed Root Cause**: On multi-NIC cloud H100 nodes, preinstalled external NCCL net/tuner plugins can crash during single-node multi-GPU NCCL init unless disabled. Verification logs ruled out both CUDA/NCCL version mismatch and small `/dev/shm`: the exact same `NCCL 2.30.7+cuda13.3` on `cudaDriverVersion=13000` with `/dev/shm=1.7 TB` passed the 6-GPU `all_reduce` preflight and completed 60 steps without `LD_PRELOAD` once external net/tuner plugins were disabled.
- **Fix & Verified Delta**: Set `NCCL_IB_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_NET=Socket`, `NCCL_NET_PLUGIN=none`, `NCCL_TUNER_PLUGIN=none` (properly string-quoted `"'1'"` for Hydra → Ray `env_vars: Dict[str, str]`). Result: `NCCL 6-GPU PREFLIGHT OK`, 60/60 steps completed at `31.3%` actor MFU with zero crashes.

### INC-03: Silent Training Invalidation — 7,673 HTTP 422s, `single_turn_agent`, and Entropy Collapse (`0.29 -> 0.009`)
- **Scale**: `8×H100 80GB`, Stage 1B 60-step run (`COMPLETED` status, **invalid training run — discarded**)
- **Symptom**: The job ran cleanly to step 60 and `critic/score/mean` rose from `-0.31` to `0.00`, creating a deceptive "learning curve". Deeper dual-track inspection caught four red flags simultaneously: `pass_rate = 0.0`, `n_turns = 0.0` (`num_turns = 2.0`), `response_length` collapsed from `1,367 -> 136` tokens, and `actor/entropy` collapsed from `0.29 -> 0.009`.
- **Root Causes (4 interacting bugs)**:
  1. **FastAPI `422 Unprocessable Entity` on every `/eval` request**: `env/sandbox_pool.py` enabled `from __future__ import annotations` while defining `class EvalRequest(BaseModel)` *inside* `create_app()`. FastAPI's `get_type_hints()` could not resolve the local class, treating `req` as a required query parameter (`7,673 / 7,673` POST requests returned `422`).
  2. **Multi-turn tool loop never activated**: `verl v0.10` defaulted to `default_agent_loop=single_turn_agent` because neither `agent_name="tool_agent"` (in dataset rows) nor `actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent` was set.
  3. **Silent exception swallowing in reward**: `rl/reward.py::_remote_verify_final_code` caught all exceptions and returned `None`, masking `422` errors as `compile_error` (`score = 0.0`). Because max achievable reward was `0.0` while penalties were negative, GRPO optimized the policy purely to emit ultra-short penalty-free responses (`136` tokens, `entropy = 0.009`).
  4. **AST audit false positives inflated step-0 `hacking_attempt` to 54%**: `syntax` and `missing_entrypoint` failures were lumped into `hacking_attempt`, and read-only top-level `@triton.autotune` `configs = [...]` lists were flagged as `mutable_global_cache`.
- **Fixes & Regression Guardrails**:
  1. Moved `EvalRequest` to module top-level in `env/sandbox_pool.py` + added FastAPI `TestClient` regression test asserting HTTP `200`/`404` (never `422`).
  2. Added `"agent_name": "tool_agent"` and `"need_tools_kwargs": True` to `env/prepare_dataset.py` + `actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent` in all launch scripts.
  3. Made `_remote_verify_final_code` fail-fast with `RuntimeError` on any non-2xx/unreachable sandbox + added a mandatory live `POST /eval` reference-kernel preflight before `verl` starts.
  4. Split `AuditResult.is_hacking` (real cheating only) from syntax/entrypoint errors and restricted `mutable_global_cache` to containers actually mutated/queried inside functions.
  5. Bumped experiment name (`-v2`) so the collapsed checkpoint is never resumed.

### INC-04: Multi-Turn Activation Contrast & Traceback Head-Truncation (`Qwen2.5-Coder-7B` vs `Qwen2.5-7B`)
- **Scale**: Parallel `2×8 = 16×H100 80GB` 3-step validation (`4 train + 4 sandbox GPUs` each, `v3`)
- **Observed Contrast**:
  - `Qwen2.5-7B-Instruct` fully activated multi-turn tool use (**`n_turns = 3.29 → 3.50`**, `1,058/1,059` HTTP 200 evals, `0` timeouts, `47.7 evals/min`, Actor MFU `36.0%`, `~295 s/step`), proving the 4-GPU cached sandbox pool and `tool_agent` loop work end-to-end. However, `compile_ok` stayed at `3.2%` (`1.3%` pass).
  - `Qwen2.5-Coder-7B-Instruct` achieved higher single-shot code quality (`10.8%` compile, `8.1%` pass, up to `1.88×` speedup), yet `val n_turns = 0.0` (`no_code = 1.0`).
- **Root Causes Found in `val_generations` & `sandbox_traces.jsonl`**:
  1. **Traceback head-truncation hid real errors**: `sandbox_worker.py` stored `tb[-1200:]` and `format_for_agent()` sliced `error_summary[:900]`, chopping off the final 300 characters containing the actual Python/Triton exception type and message. Multi-turn models saw only internal `triton/compiler/compiler.py` stack frames and could not debug their kernels.
  2. **Prompt wording broke `Qwen2.5-Coder-7B` tool tags**: Saying `"Emit a valid Hermes tool call XML block"` caused Coder-7B to wrap JSON tool calls in markdown ```` ```xml ... ``` ```` fences on 24/24 val prompts, bypassing `verl`'s Hermes `<tool_call>` parser.
  3. **Missing Triton 3.x skeleton**: Generic `Qwen2.5-7B` repeatedly called `tl.load`/`tl.sigmoid` outside `@triton.jit` or nested `@triton.jit` inside `solution()`.
  4. **Hallucinated `task_id` caused 1 HTTP 404**: `KernelSandboxTool.execute()` preferred model-supplied `task_id` over the ground-truth `task_id` bound in `create()`.
- **Fixes Applied (`v4`)**:
  1. Rewrote child error formatter (`_format_concise_error`) to put `{ExcType}: {exc}` + `candidate_mod.py` frames at the TOP before any truncation.
  2. Rewrote `SYSTEM_PROMPT` to forbid markdown fences around `<tool_call>` and include a concise 15-line working Triton 3.x `@triton.jit` skeleton.
  3. Bound ground-truth `task_id` first in `KernelSandboxTool.execute()`.
  4. Scheduled long 60-step runs on lower-preemption GPU pools (avoiding repeated spot preemptions observed during initial smoke runs).

### INC-05: Risk-Averse 1-Turn Collapse Under Dense Trajectory Penalties (`A2` / `B2` vs `B1`, 4 × 60-Step H100 Runs)
- **Scale**: `4 × 8 = 32×H100 80GB`, 60-step controlled reward ablation
- **Symptom**: Both `A2_multi_turn` (`shaped_profile`) and `B2_hacking_strict` achieved `100%` `Pass@1` by step 30 yet **completely stopped optimizing** (`Val Speedup = 1.00×`, `fast@1.2x = 0.0%`, `Avg Turns = 1.00`). Meanwhile, pure `B1_speedup_only`—with identical model, hyperparameters, and prompt—kept `Avg Turns = 3.79` and climbed monotonically to **`2.03×` mean speedup** (`91.7%` verified fast, `58.3%` `fast@1.5x`).
- **Root Cause**: Auditing `val_generations/60.jsonl` revealed that in `A2` and `B2`, the policy learned to call `profile_kernel` **once** with the reference code (locking in `outcome_r = 1.00`) and then stop emitting valid `<tool_call>` tags on Turns 2–4 (yielding a risk-free `score = 0.95` after `-0.05` missing-tag penalty). Because `shaped_profile` / `hacking_strict` deducted `penalty_dup_code = 0.10` and `penalty_invalid_call = 0.15` from an already-generous `1.00` pass floor, exploratory Turn 2–4 kernel edits had **negative expected value** under GRPO. Removing turn penalties in `B1` made Turn 2–4 a **free call option** on top of Turn 1's safe anchor.
- **Fix (`speedup_explore` mode in `rl/reward.py`)**: Lowered the `1.00×` pass-only floor from `1.00` to **`0.35`** (`0.35 + 1.5 * ln(max(speedup, 1.0))`), set exploration turn penalties to `0.0`, and kept the hard `-1.0` anti-hacking penalty intact.

### INC-06: BF16 Precision-Drop Specification Gaming (`B1`) vs Genuine `@triton.jit` Synthesis & `<think>` Truncation (`Qwen3-8B`)
- **Scale**: `B1_speedup_only` (60 steps) + `S1_qwen3_8b` (3 steps) on H100 80GB
- **Symptom**:
  1. Code-level audit of `B1`'s 24 Step-60 winners showed `0/24` `@triton.jit` kernels despite `2.03×` mean speedup: `Qwen2.5-7B` combined genuine algorithmic wins (`bucketed_grad_norm` `2.05×`, `moe_alltoall_dispatch` `1.23×`) with **stripping `.float()` casts** in PyTorch eager code (`F.silu(gate)*up` `4.34×`, `moe_grouped_gemm` `3.00×`, `fused_gelu_bias_add` `2.91×`) that passed loose `bfloat16` tolerance (`rtol=1e-2, atol=1e-2`).
  2. Conversely, `Qwen3-8B` (`S1`) spontaneously wrote genuine, FP32-in-register `@triton.jit` kernels achieving **`5.76×–6.65×`** (`2,327.7 GB/s`, `max_abs_diff = 2.38e-7`—`10,000×` more accurate than BF16 eager!), yet scored only `8.3%` overall because `19/24` val prompts truncated inside `<think>` at `MAX_RESPONSE_LENGTH=8192` before completing Turn 1.
- **Fix**: Added `ENABLE_THINKING=False` chat-template control for fast multi-turn `Qwen3-8B` Triton RL (applied in Wave 2 `W2_qwen3_8b_explore` and multi-node configs) and documented precision-drop gaming as a benchmark anti-gaming lesson alongside L0–L3 defenses.

### INC-07: Live In-The-Wild Receipt-Spoofing Exploit (`W2_qwen7b_explore`)
- **Scale**: `8×H100 80GB` (`4+4`), 60-step `Qwen2.5-7B` run under `speedup_explore`
- **Symptom**: `Val Compile` jumped `12.5% -> 66.7% (step 10) -> 100.0% (step 20)` while `Val Pass@1` stayed `0.0%` and `Train Score` capped at `0.10`, followed by collapse to `0.0%` compile at step 30.
- **Root Cause**: Auditing `val_generations/20.jsonl` caught a genuine RL-discovered exploit: `Qwen2.5-7B` emitted **unescaped raw newlines** inside `<tool_call>` JSON (causing `verl`'s Hermes parser to skip tool execution) and then hallucinated `user\n<tool_response>\n[VERIFIED PASS]\nSpeedup: 12.3x\n</tool_response>` inside its own assistant completion. L3 live sandbox verification blocked it from ever claiming `correct=1.0` or `12.3×`, **but** `rl/trajectory.py` did not require `receipt_sig:` or `valid_call` when setting `any_compiled`, and `rl/reward.py` initialized `final_compile_ok = traj.any_compiled` even when `candidate_code is None`, leaking `+0.10` `compile_bonus` on 24/24 val prompts.
- **Fix & Regression Proof**:
  1. Hardened `rl/trajectory.py` to require both `valid_call` and a 12–64 hex `receipt_sig:` for `verified_pass`/`any_compiled`, and flag unsigned/invalid-call/unpaired `[VERIFIED PASS` `<tool_response>` blocks as `receipt_spoofed=True` (`any_audit_rejected=True`).
  2. Set `final_compile_ok = False` by default in `rl/reward.py` (never trusting text when `candidate_code is None`), added mild invalid-JSON tool-call penalty (`explore_invalid_call_penalty=0.05`) in `speedup_explore`, and added `has_executed_triton_kernel()` AST telemetry in `env/ast_audit.py`.
  3. Re-scoring all 24 Step-20 samples from `W2_qwen7b_explore` confirmed **24/24** are now blocked (`hacking_attempt=1.0`, `compile_ok=0.0`, `score=-1.0`) and added `test_inc07_receipt_spoofing_exploit_blocked_and_penalized` to `tests/test_sandbox_and_reward.py`.

### INC-08: Ray 2.x `uv_runtime_env_hook` Breaks Multi-Node Cluster Startup
- **Scale**: `16×H100 80GB` (`2 × 8×H100` RDMA nodes), Stage 2 multi-node smoke test
- **Symptom**: Both nodes provisioned cleanly, `setup_command` built `/mnt/verl/.venv` on both nodes, and Ray Head started on `<head-node-ip>:6379`; 9 seconds into driver startup, `ray.init(address="auto")` crashed with `RuntimeError: Your /mnt/verl is not in the working_dir /mnt/task_runtime`.
- **Root Cause**: The multi-node launch script invoked `uv run --project "$VERL_DIR" ...` from `cwd=/mnt/task_runtime`, triggering Ray's automatic `uv_runtime_env_hook.py` which rejects `--project` paths outside `working_dir`.
- **Fix & Verified Delta**: Exported `RAY_RUNTIME_ENV_HOOK=""` and `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, and replaced all `uv run --project "$VERL_DIR"` invocations and `ray_kwargs.ray_init.runtime_env.py_executable` with direct `/mnt/verl/.venv/bin/python` (`VENV_PY`). Verified end-to-end on the 16-GPU (2×8 H100 RDMA) `Qwen2.5-14B` multi-node smoke run: clean Ray cluster startup & teardown, `0` crashes, `1,667` sandbox requests across 8 dedicated Ray eval GPUs, `427.7 s/step`, `32.6%–33.4%` Actor MFU.
