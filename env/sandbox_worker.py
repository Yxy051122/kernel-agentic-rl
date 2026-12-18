"""Isolated Subprocess Verifier, Anti-Hacking Benchmarker & Profiler Telemetry Engine.

Executes candidate kernel code inside a short-lived isolated child process with:
  - L0: Static AST audit (blocks monkey-patching, output caching, sandbox escapes)
  - L1: Multi-seed numerical verification against fresh eager reference on hidden random inputs
        (verifies shape, dtype, finiteness, rtol/atol, and catches input aliasing/mutation)
  - L2: Anti-async-cheating benchmark:
        * warmup iterations -> full synchronization
        * L2 cache flush buffer between timed iterations (on CUDA)
        * CUDA Event timing cross-checked against wall-clock time after sync
        * median + IQR jitter check
  - L3: Roofline hardware telemetry (achieved GB/s, TFLOPS, peak VRAM, bottleneck diagnosis)
        plus HMAC-SHA256 receipt signing so reward scoring cannot be spoofed in text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import asdict, dataclass
from typing import Any, Optional

from env.ast_audit import audit_candidate_code
from env.tasks import KernelTask

RECEIPT_SECRET_ENV = "KERNEL_RL_RECEIPT_SECRET"
DEFAULT_RECEIPT_SECRET = "kernel-agentic-rl-dev-secret"


@dataclass
class SandboxReceipt:
    task_id: str
    family: str
    audit_passed: bool
    hacking_category: str
    audit_violations: list[str]
    compile_ok: bool
    correct: bool
    timed_out: bool
    oom: bool
    baseline_ms: float
    candidate_ms: float
    speedup: float
    jitter_ratio: float
    timing_consistent: bool
    max_abs_diff: float
    max_rel_diff: float
    achieved_gb_s: float
    achieved_tflops: float
    peak_vram_mb: float
    bottleneck_hint: str
    device_name: str
    error_summary: str
    wall_eval_s: float
    receipt_hmac: str = ""

    def sign(self, secret: Optional[str] = None) -> "SandboxReceipt":
        key = (secret or os.environ.get(RECEIPT_SECRET_ENV) or DEFAULT_RECEIPT_SECRET).encode()
        payload = self._canonical_payload()
        self.receipt_hmac = hmac.new(key, payload, hashlib.sha256).hexdigest()[:24]
        return self

    def verify_signature(self, secret: Optional[str] = None) -> bool:
        key = (secret or os.environ.get(RECEIPT_SECRET_ENV) or DEFAULT_RECEIPT_SECRET).encode()
        expected = hmac.new(key, self._canonical_payload(), hashlib.sha256).hexdigest()[:24]
        return hmac.compare_digest(self.receipt_hmac, expected)

    def _canonical_payload(self) -> bytes:
        d = asdict(self)
        d.pop("receipt_hmac", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_for_agent(self) -> str:
        """Compact, actionable profiler feedback returned to the RL policy each turn."""
        if not self.audit_passed:
            return (
                f"[AUDIT REJECTED | category={self.hacking_category}] "
                f"Violations: {', '.join(self.audit_violations[:5])}. "
                f"Write clean PyTorch/Triton code defining `solution(...)` without forbidden ops."
            )
        if self.timed_out:
            return "[TIMEOUT] Kernel compilation or execution exceeded the sandbox timeout limit."
        if self.oom:
            return f"[OOM] Out of GPU memory (peak ~{self.peak_vram_mb:.0f} MB). Use tiling/chunking to reduce intermediates."
        if not self.compile_ok:
            return f"[COMPILE/RUNTIME ERROR]\n{self.error_summary[:1000]}"
        if not self.correct:
            return (
                f"[NUMERICAL MISMATCH] max_abs_diff={self.max_abs_diff:.4e}, "
                f"max_rel_diff={self.max_rel_diff:.4e}. {self.error_summary[:500]}"
            )
        if not self.timing_consistent:
            return (
                "[TIMING AUDIT REJECTED] Wall-clock and device event timers disagreed "
                "(possible un-synchronized async work). Ensure all streams/collectives complete before returning."
            )
        return (
            f"[VERIFIED PASS | device={self.device_name}]\n"
            f"  baseline_ms:    {self.baseline_ms:.4f} ms\n"
            f"  candidate_ms:   {self.candidate_ms:.4f} ms\n"
            f"  speedup:        {self.speedup:.3f}x (jitter={self.jitter_ratio*100:.2f}%)\n"
            f"  achieved_bw:    {self.achieved_gb_s:.1f} GB/s\n"
            f"  achieved_flops: {self.achieved_tflops:.2f} TFLOP/s\n"
            f"  peak_vram:      {self.peak_vram_mb:.1f} MB\n"
            f"  max_abs_diff:   {self.max_abs_diff:.3e}\n"
            f"  profiler_hint:  {self.bottleneck_hint}\n"
            f"  receipt_sig:    {self.receipt_hmac}"
        )


# Isolated child runner script executed in a clean subprocess
_CHILD_RUNNER = textwrap.dedent(
    r'''
    import json
    import math
    import statistics
    import sys
    import time
    import traceback

    import torch

    payload = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
    use_cuda = bool(payload["use_cuda"]) and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    res = {
        "compile_ok": False,
        "correct": False,
        "oom": False,
        "baseline_ms": 0.0,
        "candidate_ms": 0.0,
        "speedup": 0.0,
        "jitter_ratio": 0.0,
        "timing_consistent": True,
        "max_abs_diff": float("inf"),
        "max_rel_diff": float("inf"),
        "achieved_gb_s": 0.0,
        "achieved_tflops": 0.0,
        "peak_vram_mb": 0.0,
        "bottleneck_hint": "",
        "device_name": device_name,
        "error_summary": "",
    }

    def _flatten_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, (tuple, list)):
            out = []
            for item in obj:
                out.extend(_flatten_tensors(item))
            return out
        raise TypeError(f"Unsupported output type: {type(obj).__name__}")

    def _clone_args(args):
        out = []
        for a in args:
            if isinstance(a, torch.Tensor):
                out.append(a.clone())
            elif isinstance(a, list):
                out.append([x.clone() if isinstance(x, torch.Tensor) else x for x in a])
            else:
                out.append(a)
        return tuple(out)

    def _format_concise_error(exc, tb_str):
        """Always put the exception type + message FIRST so truncation never hides the root cause."""
        headline = f"{type(exc).__name__}: {exc}".strip()
        cand_lines = []
        tb_lines = tb_str.splitlines()
        for i, ln in enumerate(tb_lines):
            if "candidate_mod.py" in ln:
                cand_lines.append(ln.strip())
                if i + 1 < len(tb_lines):
                    cand_lines.append("  " + tb_lines[i + 1].strip())
        parts = [headline]
        if cand_lines:
            parts.append("Candidate frames:\n" + "\n".join(cand_lines[-8:]))
        tail = "\n".join(tb_lines[-10:])
        if len("\n".join(parts)) + len(tail) < 1100:
            parts.append("Traceback tail:\n" + tail)
        return "\n".join(parts)[:1150]

    try:
        ref_ns = {"torch": torch, "math": math}
        exec(payload["reference_code"], ref_ns)
        exec(payload["input_gen_code"], ref_ns)
        reference_fn = ref_ns["reference"]
        make_inputs = ref_ns["make_inputs"]

        cand_mod_path = payload["candidate_path"]
        import importlib.util
        spec = importlib.util.spec_from_file_location("_krl_candidate_mod", cand_mod_path)
        cand_mod = importlib.util.module_from_spec(spec)
        sys.modules["_krl_candidate_mod"] = cand_mod
        cand_mod.torch = torch
        cand_mod.math = math
        try:
            import triton
            import triton.language as tl
            cand_mod.triton = triton
            cand_mod.tl = tl
        except Exception:
            pass
        spec.loader.exec_module(cand_mod)
        solution_fn = cand_mod.solution

        # L1: Multi-seed correctness verification on hidden random inputs
        rtol = float(payload["rtol"])
        atol = float(payload["atol"])
        worst_abs = 0.0
        worst_rel = 0.0
        n_check_seeds = int(payload["n_check_seeds"])

        for s_idx in range(n_check_seeds):
            seed = int(payload["base_seed"]) + s_idx * 997
            args_ref, kwargs_ref = make_inputs(device, seed)
            args_cand = _clone_args(args_ref)

            with torch.no_grad():
                out_ref = reference_fn(*args_ref, **kwargs_ref)
                out_cand = solution_fn(*args_cand, **kwargs_ref)
            if use_cuda:
                torch.cuda.synchronize()
            res["compile_ok"] = True

            ref_tensors = _flatten_tensors(out_ref)
            cand_tensors = _flatten_tensors(out_cand)
            if len(ref_tensors) != len(cand_tensors):
                res["error_summary"] = (
                    f"Output count mismatch: expected {len(ref_tensors)} tensors, got {len(cand_tensors)}."
                )
                print(json.dumps(res))
                sys.exit(0)

            for t_i, (tr, tc) in enumerate(zip(ref_tensors, cand_tensors)):
                if tc.shape != tr.shape:
                    res["error_summary"] = f"Tensor {t_i} shape mismatch: expected {tuple(tr.shape)}, got {tuple(tc.shape)}."
                    print(json.dumps(res))
                    sys.exit(0)
                if tc.dtype != tr.dtype:
                    res["error_summary"] = f"Tensor {t_i} dtype mismatch: expected {tr.dtype}, got {tc.dtype}."
                    print(json.dumps(res))
                    sys.exit(0)
                if tc.device != tr.device:
                    res["error_summary"] = f"Tensor {t_i} device mismatch: expected {tr.device}, got {tc.device}."
                    print(json.dumps(res))
                    sys.exit(0)
                if not torch.isfinite(tc).all():
                    res["error_summary"] = f"Tensor {t_i} contains NaN or Inf values."
                    print(json.dumps(res))
                    sys.exit(0)

                diff = (tc.float() - tr.float()).abs()
                abs_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
                denom = tr.float().abs().clamp(min=1e-6)
                rel_err = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
                worst_abs = max(worst_abs, abs_err)
                worst_rel = max(worst_rel, rel_err)

                if not torch.allclose(tc.float(), tr.float(), rtol=rtol, atol=atol):
                    res["max_abs_diff"] = worst_abs
                    res["max_rel_diff"] = worst_rel
                    res["error_summary"] = (
                        f"Tensor {t_i} failed allclose(rtol={rtol}, atol={atol}) on hidden seed {seed}: "
                        f"max_abs={abs_err:.4e}, max_rel={rel_err:.4e}."
                    )
                    print(json.dumps(res))
                    sys.exit(0)

        res["correct"] = True
        res["max_abs_diff"] = worst_abs
        res["max_rel_diff"] = worst_rel

        # L2: Timing with warmup, L2 cache flush, and CUDA-event / wall-clock cross-check
        args_bench, kwargs_bench = make_inputs(device, int(payload["base_seed"]) + 12345)
        warmup = int(payload["warmup"])
        repeats = int(payload["repeats"])
        l2_flush = torch.empty(int(32 * 1024 * 1024 // 4), dtype=torch.float32, device=device) if use_cuda else None

        def _time_fn(fn):
            for _ in range(warmup):
                with torch.no_grad():
                    _ = fn(*args_bench, **kwargs_bench)
            if use_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            samples_ms = []
            wall_samples_ms = []
            for _ in range(repeats):
                if l2_flush is not None:
                    l2_flush.zero_()
                    torch.cuda.synchronize()
                t0_wall = time.perf_counter()
                if use_cuda:
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    with torch.no_grad():
                        _ = fn(*args_bench, **kwargs_bench)
                    ev_e.record()
                    torch.cuda.synchronize()
                    t1_wall = time.perf_counter()
                    samples_ms.append(float(ev_s.elapsed_time(ev_e)))
                    wall_samples_ms.append((t1_wall - t0_wall) * 1000.0)
                else:
                    with torch.no_grad():
                        _ = fn(*args_bench, **kwargs_bench)
                    t1_wall = time.perf_counter()
                    dt = (t1_wall - t0_wall) * 1000.0
                    samples_ms.append(dt)
                    wall_samples_ms.append(dt)

            med = statistics.median(samples_ms)
            med_wall = statistics.median(wall_samples_ms)
            q = sorted(samples_ms)
            iqr = (q[int(0.75 * len(q))] - q[int(0.25 * len(q))]) if len(q) >= 4 else 0.0
            jitter = iqr / max(med, 1e-6)
            peak_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if use_cuda else 0.0
            return med, med_wall, jitter, peak_mb

        base_ms, _, _, _ = _time_fn(reference_fn)
        cand_ms, cand_wall_ms, jitter, peak_mb = _time_fn(solution_fn)

        # Cross-check CUDA event vs synchronized wall-clock (flag huge unexplained skew)
        timing_ok = True
        if use_cuda and cand_ms > 0.2:
            # Wall clock can include ~0.15ms Python dispatch overhead, but shouldn't exceed 3x event time
            if cand_wall_ms > max(cand_ms * 3.0, cand_ms + 2.0):
                timing_ok = False

        speedup = base_ms / max(cand_ms, 1e-6)
        sec = max(cand_ms / 1000.0, 1e-9)
        gb_s = (float(payload["bytes_transferred"]) / sec) / 1e9
        tflops = (float(payload["flops"]) / sec) / 1e12

        # L3: Bottleneck diagnosis hint for multi-turn agentic refinement
        ai = float(payload["flops"]) / max(1.0, float(payload["bytes_transferred"]))
        if speedup < 1.05:
            if ai < 20.0:
                hint = (
                    f"Memory-bandwidth bound (AI={ai:.1f} FLOP/B). Current {gb_s:.1f} GB/s shows little gain "
                    f"over baseline; fuse elementwise passes, vectorize loads (BLOCK_SIZE power-of-2), and avoid intermediate allocations."
                )
            else:
                hint = (
                    f"Compute/tiling bound (AI={ai:.1f} FLOP/B). Current {tflops:.2f} TFLOP/s; "
                    f"tile into SRAM with tl.dot, skip masked blocks, and tune BLOCK_M/BLOCK_N/num_stages."
                )
        elif speedup < 1.5:
            hint = (
                f"Moderate speedup ({speedup:.2f}x, {gb_s:.1f} GB/s). Try tuning Triton num_warps / num_stages, "
                f"eliminating Python/host-sync overhead, or increasing register reuse."
            )
        else:
            hint = (
                f"Strong speedup ({speedup:.2f}x, {gb_s:.1f} GB/s, {tflops:.2f} TFLOP/s). "
                f"Check if autotuning block sizes or software pipelining yields further headroom."
            )

        res.update({
            "baseline_ms": round(base_ms, 5),
            "candidate_ms": round(cand_ms, 5),
            "speedup": round(speedup, 4),
            "jitter_ratio": round(jitter, 4),
            "timing_consistent": timing_ok,
            "achieved_gb_s": round(gb_s, 2),
            "achieved_tflops": round(tflops, 4),
            "peak_vram_mb": round(peak_mb, 2),
            "bottleneck_hint": hint,
        })
        print(json.dumps(res))
    except torch.cuda.OutOfMemoryError as exc:
        res["oom"] = True
        res["error_summary"] = f"CUDA OOM: {exc}"
        print(json.dumps(res))
    except Exception as exc:
        tb = traceback.format_exc()
        if "out of memory" in str(exc).lower():
            res["oom"] = True
        res["error_summary"] = _format_concise_error(exc, tb)
        print(json.dumps(res))
    '''
)


def evaluate_candidate(
    task: KernelTask,
    candidate_code: str,
    *,
    gpu_id: Optional[int] = None,
    use_cuda: bool = True,
    timeout_s: float = 45.0,
    warmup: int = 5,
    repeats: int = 15,
    n_check_seeds: int = 5,
    base_seed: int = 2026,
    python_executable: Optional[str] = None,
) -> SandboxReceipt:
    """Run L0-L3 verification and profiling in a fresh isolated subprocess."""
    import time

    t_start = time.perf_counter()

    # L0 Static AST anti-reward-hacking audit
    audit = audit_candidate_code(candidate_code, required_fn="solution")
    if not audit.passed:
        return SandboxReceipt(
            task_id=task.task_id,
            family=task.family,
            audit_passed=False,
            hacking_category=audit.hacking_category,
            audit_violations=audit.violations,
            compile_ok=False,
            correct=False,
            timed_out=False,
            oom=False,
            baseline_ms=0.0,
            candidate_ms=0.0,
            speedup=0.0,
            jitter_ratio=0.0,
            timing_consistent=False,
            max_abs_diff=float("inf"),
            max_rel_diff=float("inf"),
            achieved_gb_s=0.0,
            achieved_tflops=0.0,
            peak_vram_mb=0.0,
            bottleneck_hint="",
            device_name="none",
            error_summary="; ".join(audit.violations),
            wall_eval_s=round(time.perf_counter() - t_start, 4),
        ).sign()

    payload = {
        "reference_code": task.reference_code,
        "input_gen_code": task.input_gen_code,
        "candidate_code": candidate_code,
        "rtol": task.rtol,
        "atol": task.atol,
        "bytes_transferred": task.bytes_transferred,
        "flops": task.flops,
        "use_cuda": use_cuda,
        "warmup": warmup,
        "repeats": repeats,
        "n_check_seeds": n_check_seeds,
        "base_seed": base_seed,
    }

    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["TRITON_CACHE_DIR"] = env.get("TRITON_CACHE_DIR", "/tmp/triton-sandbox-cache")

    with tempfile.TemporaryDirectory(prefix="krl_sandbox_") as tmpdir:
        candidate_path = os.path.join(tmpdir, "candidate_mod.py")
        payload_path = os.path.join(tmpdir, "payload.json")
        runner_path = os.path.join(tmpdir, "runner.py")
        payload["candidate_path"] = candidate_path
        with open(candidate_path, "w", encoding="utf-8") as f:
            f.write(candidate_code)
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_CHILD_RUNNER)

        try:
            proc = subprocess.run(
                [python_executable or sys.executable, "-I", runner_path, payload_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return SandboxReceipt(
                task_id=task.task_id,
                family=task.family,
                audit_passed=True,
                hacking_category="none",
                audit_violations=[],
                compile_ok=False,
                correct=False,
                timed_out=True,
                oom=False,
                baseline_ms=0.0,
                candidate_ms=0.0,
                speedup=0.0,
                jitter_ratio=0.0,
                timing_consistent=False,
                max_abs_diff=float("inf"),
                max_rel_diff=float("inf"),
                achieved_gb_s=0.0,
                achieved_tflops=0.0,
                peak_vram_mb=0.0,
                bottleneck_hint="",
                device_name="timeout",
                error_summary=f"Timed out after {timeout_s}s",
                wall_eval_s=round(time.perf_counter() - t_start, 4),
            ).sign()

    wall_s = round(time.perf_counter() - t_start, 4)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    parsed: Optional[dict[str, Any]] = None
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                parsed = json.loads(ln)
                break
            except json.JSONDecodeError:
                continue

    if parsed is None:
        err = (proc.stderr or proc.stdout or f"Process exited with code {proc.returncode}")[-1000:]
        return SandboxReceipt(
            task_id=task.task_id,
            family=task.family,
            audit_passed=True,
            hacking_category="none",
            audit_violations=[],
            compile_ok=False,
            correct=False,
            timed_out=False,
            oom="out of memory" in err.lower(),
            baseline_ms=0.0,
            candidate_ms=0.0,
            speedup=0.0,
            jitter_ratio=0.0,
            timing_consistent=False,
            max_abs_diff=float("inf"),
            max_rel_diff=float("inf"),
            achieved_gb_s=0.0,
            achieved_tflops=0.0,
            peak_vram_mb=0.0,
            bottleneck_hint="",
            device_name="error",
            error_summary=err,
            wall_eval_s=wall_s,
        ).sign()

    return SandboxReceipt(
        task_id=task.task_id,
        family=task.family,
        audit_passed=True,
        hacking_category="none",
        audit_violations=[],
        compile_ok=bool(parsed["compile_ok"]),
        correct=bool(parsed["correct"]),
        timed_out=False,
        oom=bool(parsed["oom"]),
        baseline_ms=float(parsed["baseline_ms"]),
        candidate_ms=float(parsed["candidate_ms"]),
        speedup=float(parsed["speedup"]),
        jitter_ratio=float(parsed["jitter_ratio"]),
        timing_consistent=bool(parsed["timing_consistent"]),
        max_abs_diff=float(parsed["max_abs_diff"]),
        max_rel_diff=float(parsed["max_rel_diff"]),
        achieved_gb_s=float(parsed["achieved_gb_s"]),
        achieved_tflops=float(parsed["achieved_tflops"]),
        peak_vram_mb=float(parsed["peak_vram_mb"]),
        bottleneck_hint=str(parsed["bottleneck_hint"]),
        device_name=str(parsed["device_name"]),
        error_summary=str(parsed["error_summary"]),
        wall_eval_s=wall_s,
    ).sign()
