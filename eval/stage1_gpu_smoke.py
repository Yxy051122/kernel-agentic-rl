"""Stage 1 Real-CUDA End-to-End Verification & Multi-GPU Sandbox Pool Stress Test.

Verifies on a real GPU node:
  1. All 12 benchmark families pass L0-L3 verification & roofline profiling on CUDA
  2. Real Triton JIT fused SwiGLU kernel compiles & verifies inside the isolated sandbox
  3. All available GPUs run concurrent evaluations through LocalGPUSandboxPool with zero interference
"""

from __future__ import annotations

import asyncio
import json
import os
import textwrap
import time
from pathlib import Path

import torch

from env.sandbox_pool import LocalGPUSandboxPool
from env.sandbox_worker import evaluate_candidate
from env.tasks import build_task_suite

TRITON_SWIGLU_CANDIDATE = textwrap.dedent(
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_swiglu_kernel(g_ptr, u_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(o_ptr + offs, out.to(tl.bfloat16), mask=mask)

    def solution(gate, up):
        out = torch.empty_like(gate)
        n = gate.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _fused_swiglu_kernel[grid](gate, up, out, n, BLOCK=BLOCK, num_warps=8)
        return out
    """
).strip()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for Stage 1 GPU smoke test"
    ngpus = torch.cuda.device_count()
    dev_name = torch.cuda.get_device_name(0)
    print(f"Device: {dev_name} x {ngpus} | torch={torch.__version__} | cuda={torch.version.cuda}")

    suite = build_task_suite("bfloat16")
    report: dict = {
        "device": dev_name,
        "num_gpus": ngpus,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "families": {},
        "triton_checks": {},
    }

    # 1. Verify all 12 benchmark families on GPU 0
    seen: set[str] = set()
    family_tasks = []
    for task in suite["val"]:
        if task.family in seen:
            continue
        seen.add(task.family)
        family_tasks.append(task)
        cand = task.reference_code.replace("def reference(", "def solution(", 1)
        rec = evaluate_candidate(task, cand, gpu_id=0, use_cuda=True, warmup=5, repeats=15)
        report["families"][task.family] = {
            "task_id": task.task_id,
            "correct": rec.correct,
            "timing_consistent": rec.timing_consistent,
            "baseline_ms": rec.baseline_ms,
            "candidate_ms": rec.candidate_ms,
            "jitter_pct": round(rec.jitter_ratio * 100, 2),
            "achieved_gb_s": rec.achieved_gb_s,
            "achieved_tflops": rec.achieved_tflops,
            "peak_vram_mb": rec.peak_vram_mb,
            "error": rec.error_summary[:300],
        }
        print(
            f"[12-FAM] {task.family:25s} ok={rec.correct} timing={rec.timing_consistent} "
            f"base={rec.baseline_ms:7.3f}ms jitter={rec.jitter_ratio*100:4.2f}% "
            f"bw={rec.achieved_gb_s:7.1f}GB/s flops={rec.achieved_tflops:6.2f}TF vram={rec.peak_vram_mb:6.1f}MB"
        )
        assert rec.correct and rec.timing_consistent, f"Family {task.family} failed: {rec.error_summary}"

    # 2. Verify real Triton fused SwiGLU kernel inside the anti-hacking sandbox
    swiglu_task = next(t for t in suite["val"] if t.family == "fused_swiglu")
    rec_tri = evaluate_candidate(
        swiglu_task, TRITON_SWIGLU_CANDIDATE, gpu_id=0, use_cuda=True, warmup=5, repeats=20
    )
    report["triton_checks"]["fused_swiglu"] = rec_tri.to_dict()
    print("[TRITON-CHECK]\n" + rec_tri.format_for_agent())
    assert rec_tri.correct and rec_tri.timing_consistent, f"Triton SwiGLU failed: {rec_tri.error_summary}"

    # 3. Concurrent N-GPU Sandbox Pool Stress Test (32 evals across all physical GPUs)
    async def _stress() -> dict:
        pool = LocalGPUSandboxPool(
            gpu_ids=list(range(ngpus)), use_cuda=True, timeout_s=60.0, warmup=3, repeats=10
        )
        jobs = [
            pool.evaluate(
                family_tasks[i % len(family_tasks)],
                family_tasks[i % len(family_tasks)].reference_code.replace("def reference(", "def solution(", 1),
            )
            for i in range(32)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(*jobs)
        wall = time.perf_counter() - t0
        passed = sum(1 for r, _ in results if r.correct and r.timing_consistent)
        snap = pool.telemetry.snapshot()
        snap["wall_s_for_32_evals"] = round(wall, 2)
        snap["passed_32"] = passed
        return snap

    stress_stats = asyncio.run(_stress())
    report["pool_stress_ngpu"] = stress_stats
    print("[POOL STRESS]", json.dumps(stress_stats, indent=2))
    assert stress_stats["passed_32"] == 32, f"Expected 32/32 passed, got {stress_stats}"

    out_dir = Path(os.environ.get("OUT_DIR") or "/mnt/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage1_smoke_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Stage 1 GPU Smoke PASSED! Saved report to {out_path}")


if __name__ == "__main__":
    main()
