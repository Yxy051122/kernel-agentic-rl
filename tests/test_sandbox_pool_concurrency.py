"""High-concurrency stress tests for GPU Sandbox Pool (144 concurrent HTTP requests,
single-flight coalescing, LRU receipt cache, and timeout vs HTTP-error separation).

Run the fast version in normal pytest (~2s):
    pytest tests/test_sandbox_pool_concurrency.py -v

Run the exact 4.0s-per-eval 144-concurrent stress test (takes ~144s over 4 simulated GPUs):
    KRL_STRESS_SLEEP_S=4.0 pytest tests/test_sandbox_pool_concurrency.py -v -s
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import socket
import threading
import time
from typing import Any

import pytest
import requests

from env.sandbox_pool import CachedSandboxPool, PoolTelemetry, create_app
from env.sandbox_worker import SandboxReceipt
from env.tasks import KernelTask, build_task_suite
from rl.reward import compute_score


class _SimulatedGPUPool:
    """Fake N-GPU pool with strict 1-eval-per-GPU concurrency and configurable sleep."""

    def __init__(self, num_gpus: int, sleep_s: float) -> None:
        self.num_gpus = num_gpus
        self.sleep_s = sleep_s
        self.telemetry = PoolTelemetry()
        self.actual_gpu_calls = 0
        self._queue: asyncio.Queue[int] | None = None

    def _ensure_queue(self) -> asyncio.Queue[int]:
        if self._queue is None:
            q: asyncio.Queue[int] = asyncio.Queue()
            for gid in range(self.num_gpus):
                q.put_nowait(gid)
            self._queue = q
        return self._queue

    async def evaluate(self, task: KernelTask, code: str) -> tuple[SandboxReceipt, float]:
        q = self._ensure_queue()
        t_enq = time.perf_counter()
        gid = await q.get()
        queue_wait_ms = (time.perf_counter() - t_enq) * 1000.0
        try:
            self.actual_gpu_calls += 1
            t_ev = time.perf_counter()
            await asyncio.sleep(self.sleep_s)
            eval_ms = (time.perf_counter() - t_ev) * 1000.0
            rec = SandboxReceipt(
                task_id=task.task_id,
                family=task.family,
                audit_passed=True,
                hacking_category="none",
                audit_violations=[],
                compile_ok=True,
                correct=True,
                timed_out=False,
                oom=False,
                baseline_ms=1.0,
                candidate_ms=0.5,
                speedup=2.0,
                jitter_ratio=0.01,
                timing_consistent=True,
                max_abs_diff=0.0,
                max_rel_diff=0.0,
                achieved_gb_s=2100.0,
                achieved_tflops=8.0,
                peak_vram_mb=256.0,
                bottleneck_hint="ok",
                device_name=f"sim-gpu-{gid}",
                error_summary="",
                wall_eval_s=round(self.sleep_s, 4),
            ).sign()
            self.telemetry.record(rec, queue_wait_ms, eval_ms)
            return rec, queue_wait_ms
        finally:
            q.put_nowait(gid)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_uvicorn_in_thread(app: Any, port: int):
    import uvicorn

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return server, thread
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("uvicorn test server failed to start")


def test_single_flight_and_lru_cache_dedup_144_requests():
    """18 tasks x 8 identical concurrent rollouts + 144 final re-evals -> only 18 GPU runs."""
    suite = build_task_suite("bfloat16")
    tasks = suite["val"][:18]
    inner = _SimulatedGPUPool(num_gpus=4, sleep_s=0.05)
    pool = CachedSandboxPool(inner, max_cache_size=256)

    async def _run() -> dict[str, Any]:
        # Wave 1: 144 concurrent requests (18 distinct codes x 8 copies each)
        wave1 = [
            pool.evaluate(t, f"def solution(x):\n    # task {t.task_id}\n    return x\n")
            for t in tasks
            for _ in range(8)
        ]
        res1 = await asyncio.gather(*wave1)
        assert len(res1) == 144
        assert all(r.correct for r, _ in res1)

        # Wave 2: 144 final-code reward re-verifications (must be 100% instant cache hits)
        t0 = time.perf_counter()
        wave2 = [
            pool.evaluate(t, f"def solution(x):\n    # task {t.task_id}\n    return x\n")
            for t in tasks
            for _ in range(8)
        ]
        res2 = await asyncio.gather(*wave2)
        wave2_s = time.perf_counter() - t0
        assert len(res2) == 144
        assert wave2_s < 0.5, f"Wave 2 cache hits should be instant, took {wave2_s:.2f}s"
        return pool.telemetry.snapshot()

    snap = asyncio.run(_run())
    assert inner.actual_gpu_calls == 18, f"Expected 18 GPU runs, got {inner.actual_gpu_calls}"
    assert snap["total_requests"] == 288
    assert snap["total_gpu_evals"] == 18
    assert snap["inflight_coalesced"] + snap["cache_hits"] == 270
    assert snap["dedup_rate"] == pytest.approx(270 / 288, abs=1e-3)


def test_144_concurrent_unique_http_requests_no_timeout():
    """Real uvicorn HTTP server + 144 simultaneous unique requests across 4 GPU slots: 0 timeouts.

    Set KRL_STRESS_SLEEP_S=4.0 to run the exact 4-second real-time queue-drain stress test.
    """
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")

    sleep_s = float(os.getenv("KRL_STRESS_SLEEP_S", "0.05"))
    client_timeout = max(600.0, sleep_s * 144.0)
    suite = build_task_suite("bfloat16")
    tasks = suite["val"]  # 24 tasks
    inner = _SimulatedGPUPool(num_gpus=4, sleep_s=sleep_s)
    app = create_app(inner, dtype="bfloat16", enable_cache=True)
    port = _free_port()
    server, thread = _start_uvicorn_in_thread(app, port)

    try:
        url = f"http://127.0.0.1:{port}/eval"
        payloads = [
            {
                "task_id": tasks[i % len(tasks)].task_id,
                "code": f"def solution(x):\n    # unique candidate {i}\n    return x\n",
            }
            for i in range(144)
        ]

        def _post(p: dict[str, str]) -> tuple[int, bool]:
            r = requests.post(url, json=p, timeout=client_timeout)
            if r.status_code != 200:
                return r.status_code, False
            return 200, bool(r.json()["receipt"]["correct"])

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=144) as ex:
            results = list(ex.map(_post, payloads))
        wall_s = time.perf_counter() - t0

        assert len(results) == 144
        assert all(code == 200 and ok for code, ok in results), (
            f"Failures among 144 requests: {[r for r in results if r != (200, True)][:5]}"
        )
        assert inner.actual_gpu_calls == 144

        # Immediate wave 2: all 144 final-code re-verifications hit LRU cache with 0 extra GPU work
        t_cache = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=144) as ex:
            results2 = list(ex.map(_post, payloads))
        cache_s = time.perf_counter() - t_cache
        assert all(code == 200 and ok for code, ok in results2)
        assert inner.actual_gpu_calls == 144
        assert cache_s < 5.0

        stats = requests.get(f"http://127.0.0.1:{port}/stats", timeout=5.0).json()
        assert stats["total_requests"] == 288
        assert stats["cache_hits"] == 144
        assert stats["timeout_count"] == 0
        print(
            f"\n[144-CONCURRENCY OK] sleep={sleep_s}s wave1={wall_s:.2f}s "
            f"wave2_cached={cache_s:.2f}s gpu_evals={stats['total_gpu_evals']}"
        )
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_reward_separates_queue_timeout_from_http_4xx_5xx(monkeypatch: pytest.MonkeyPatch):
    """Queue timeouts must NOT abort training; HTTP 422/500 MUST raise RuntimeError."""
    code_str = "<final_code>\ndef solution(x): return x\n</final_code>"

    # 1. Timeout -> retries and returns non-crashing timed_out score with sandbox_timeout_error=1.0
    def _raise_timeout(*args, **kwargs):
        raise requests.ReadTimeout("simulated slow queue")

    monkeypatch.setattr(requests, "post", _raise_timeout)
    out = compute_score(
        "kernel_rsi_rl",
        code_str,
        {"task_id": "t1"},
        mode="shaped_profile",
        sandbox_url="http://127.0.0.1:8790/eval",
        strict_sandbox=True,
    )
    assert out["sandbox_timeout_error"] == 1.0
    assert out["hacking_attempt"] == 0.0
    assert out["cat_timeout_or_oom"] == 1.0

    # 2. HTTP 422 -> MUST fail fast with RuntimeError
    class _Resp422:
        status_code = 422

        def raise_for_status(self):
            raise requests.HTTPError("422 Unprocessable Entity")

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp422())
    with pytest.raises(RuntimeError, match="422 Unprocessable Entity"):
        compute_score(
            "kernel_rsi_rl",
            code_str,
            {"task_id": "t1"},
            mode="shaped_profile",
            sandbox_url="http://127.0.0.1:8790/eval",
            strict_sandbox=True,
        )
