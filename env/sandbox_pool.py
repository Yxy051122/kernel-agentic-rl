"""High-Concurrency GPU Sandbox Evaluation Pool (HTTP + Optional Ray Actor Backend).

Architecture for Multi-Node Big-GPU Agentic RL (8 / 32 / 64+ GPUs):
  - Decouples real-GPU kernel compilation & benchmarking from vLLM rollout and FSDP trainer nodes.
  - Each worker holds EXCLUSIVE ownership of a single physical GPU (1 eval at a time per GPU)
    so concurrent rollouts NEVER pollute each other's CUDA timing or trigger cross-job OOMs.
  - Bounded LRU Receipt Cache + Single-Flight In-Flight Coalescing keyed by (task_id, code_hash):
      * Identical candidates submitted concurrently across a GRPO group coalesce onto 1 GPU run.
      * Final `<final_code>` reward verification reuses the already-verified tool-turn receipt
        in O(1) without burning another GPU eval slot.
  - Exposes a FastAPI HTTP service (`POST /eval`, `GET /health`, `GET /stats`) with
    client-disconnect checks before acquiring GPU slots.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from env.sandbox_worker import SandboxReceipt, evaluate_candidate
from env.tasks import KernelTask, build_task_suite

try:
    from fastapi import Request as FastAPIRequest
    from pydantic import BaseModel as _PydanticBaseModel

    class EvalRequest(_PydanticBaseModel):
        task_id: str
        code: str
except ImportError:
    EvalRequest = Any  # type: ignore[misc, assignment]
    FastAPIRequest = Any  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)


def make_cache_key(task_id: str, code: str) -> str:
    norm = "\n".join(ln.rstrip() for ln in code.strip().splitlines())
    digest = hashlib.sha256(f"{task_id}\0{norm}".encode("utf-8")).hexdigest()[:24]
    return f"{task_id}:{digest}"


@dataclass
class PoolTelemetry:
    total_requests: int = 0
    total_gpu_evals: int = 0
    cache_hits: int = 0
    inflight_coalesced: int = 0
    dropped_disconnected: int = 0
    total_passed: int = 0
    total_compile_ok: int = 0
    total_audit_rejected: int = 0
    total_compile_failed: int = 0
    total_numerical_failed: int = 0
    total_timeouts: int = 0
    total_ooms: int = 0
    queue_wait_ms_window: deque[float] = field(default_factory=lambda: deque(maxlen=1000))
    eval_ms_window: deque[float] = field(default_factory=lambda: deque(maxlen=1000))
    started_at: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        receipt: SandboxReceipt,
        queue_wait_ms: float,
        eval_ms: float,
        *,
        from_cache: bool = False,
        coalesced: bool = False,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if from_cache:
                self.cache_hits += 1
            elif coalesced:
                self.inflight_coalesced += 1
            else:
                self.total_gpu_evals += 1
            if receipt.compile_ok:
                self.total_compile_ok += 1
            if receipt.correct and receipt.timing_consistent:
                self.total_passed += 1
            elif not receipt.audit_passed:
                self.total_audit_rejected += 1
            elif receipt.timed_out:
                self.total_timeouts += 1
            elif receipt.oom:
                self.total_ooms += 1
            elif not receipt.compile_ok:
                self.total_compile_failed += 1
            else:
                self.total_numerical_failed += 1
            self.queue_wait_ms_window.append(queue_wait_ms)
            self.eval_ms_window.append(eval_ms)

    def record_disconnect_drop(self) -> None:
        with self._lock:
            self.dropped_disconnected += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            uptime_min = max((time.time() - self.started_at) / 60.0, 1e-3)
            qw = sorted(self.queue_wait_ms_window)
            ev = sorted(self.eval_ms_window)
            dedup_total = self.cache_hits + self.inflight_coalesced
            return {
                "total_requests": self.total_requests,
                "total_gpu_evals": self.total_gpu_evals,
                "cache_hits": self.cache_hits,
                "inflight_coalesced": self.inflight_coalesced,
                "dedup_rate": round(dedup_total / max(1, self.total_requests), 4),
                "dropped_disconnected": self.dropped_disconnected,
                "compile_ok_rate": round(self.total_compile_ok / max(1, self.total_requests), 4),
                "pass_rate": round(self.total_passed / max(1, self.total_requests), 4),
                "audit_reject_rate": round(self.total_audit_rejected / max(1, self.total_requests), 4),
                "compile_failed_count": self.total_compile_failed,
                "numerical_failed_count": self.total_numerical_failed,
                "timeout_count": self.total_timeouts,
                "oom_count": self.total_ooms,
                "evals_per_min": round(self.total_requests / uptime_min, 2),
                "gpu_evals_per_min": round(self.total_gpu_evals / uptime_min, 2),
                "queue_wait_p50_ms": round(qw[len(qw) // 2], 1) if qw else 0.0,
                "queue_wait_p95_ms": round(qw[int(0.95 * len(qw))], 1) if qw else 0.0,
                "eval_p50_ms": round(ev[len(ev) // 2], 1) if ev else 0.0,
                "eval_p95_ms": round(ev[int(0.95 * len(ev))], 1) if ev else 0.0,
            }


class CachedSandboxPool:
    """LRU Receipt Cache + Single-Flight In-Flight Coalescing wrapper over any GPU pool."""

    def __init__(self, inner: Any, max_cache_size: int = 4096) -> None:
        self.inner = inner
        self.max_cache_size = max(1, int(max_cache_size))
        self.telemetry: PoolTelemetry = getattr(inner, "telemetry", PoolTelemetry())
        self._cache: OrderedDict[str, SandboxReceipt] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[tuple[SandboxReceipt, float]]] = {}

    async def evaluate(self, task: KernelTask, code: str) -> tuple[SandboxReceipt, float]:
        key = make_cache_key(task.task_id, code)

        # 1. Instant LRU cache hit (O(1), zero GPU usage)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.telemetry.record(cached, 0.0, 0.0, from_cache=True)
            return cached, 0.0

        # 2. Single-flight coalescing: join identical in-flight evaluation
        existing_fut = self._inflight.get(key)
        if existing_fut is not None:
            t_wait = time.perf_counter()
            receipt, _ = await asyncio.shield(existing_fut)
            wait_ms = (time.perf_counter() - t_wait) * 1000.0
            self.telemetry.record(receipt, wait_ms, 0.0, coalesced=True)
            return receipt, wait_ms

        # 3. Leader executes once on inner GPU pool and broadcasts to waiters
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[SandboxReceipt, float]] = loop.create_future()
        self._inflight[key] = fut
        try:
            receipt, queue_wait_ms = await self.inner.evaluate(task, code)
            if not receipt.timed_out:
                self._cache[key] = receipt
                self._cache.move_to_end(key)
                while len(self._cache) > self.max_cache_size:
                    self._cache.popitem(last=False)
            if not fut.done():
                fut.set_result((receipt, queue_wait_ms))
            return receipt, queue_wait_ms
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)


class LocalGPUSandboxPool:
    """Exclusive-GPU queue backed by local subprocess workers (1 pinned GPU per slot)."""

    def __init__(
        self,
        gpu_ids: list[Optional[int]],
        *,
        use_cuda: bool = True,
        timeout_s: float = 45.0,
        warmup: int = 5,
        repeats: int = 15,
    ) -> None:
        self.gpu_ids = gpu_ids or [None]
        self.use_cuda = use_cuda
        self.timeout_s = timeout_s
        self.warmup = warmup
        self.repeats = repeats
        self.telemetry = PoolTelemetry()
        self._queue: Optional[asyncio.Queue[Optional[int]]] = None

    def _ensure_queue(self) -> asyncio.Queue[Optional[int]]:
        if self._queue is None:
            q: asyncio.Queue[Optional[int]] = asyncio.Queue()
            for gid in self.gpu_ids:
                q.put_nowait(gid)
            self._queue = q
        return self._queue

    async def evaluate(self, task: KernelTask, code: str) -> tuple[SandboxReceipt, float]:
        q = self._ensure_queue()
        t_enq = time.perf_counter()
        gpu_id = await q.get()
        queue_wait_ms = (time.perf_counter() - t_enq) * 1000.0
        try:
            t_ev = time.perf_counter()
            receipt = await asyncio.to_thread(
                evaluate_candidate,
                task,
                code,
                gpu_id=gpu_id,
                use_cuda=self.use_cuda,
                timeout_s=self.timeout_s,
                warmup=self.warmup,
                repeats=self.repeats,
            )
            eval_ms = (time.perf_counter() - t_ev) * 1000.0
            self.telemetry.record(receipt, queue_wait_ms, eval_ms)
            return receipt, queue_wait_ms
        finally:
            q.put_nowait(gpu_id)


class RayGPUSandboxPool:
    """Multi-node Ray actor pool: each actor owns 1 dedicated GPU across the cluster."""

    def __init__(
        self,
        num_workers: int,
        *,
        timeout_s: float = 45.0,
        warmup: int = 5,
        repeats: int = 15,
        ray_resource: str = "",
    ) -> None:
        import ray

        if not ray.is_initialized():
            ray.init(address="auto", ignore_reinit_error=True)

        remote_kwargs: dict[str, Any] = {"num_gpus": 1, "max_restarts": 5, "max_task_retries": 1}
        if ray_resource:
            remote_kwargs["resources"] = {ray_resource: 1}

        @ray.remote(**remote_kwargs)
        class _EvalActor:
            def ping(self) -> str:
                import socket
                return socket.gethostname()

            def run(self, task_obj: KernelTask, code_str: str, timeout: float, w: int, r: int) -> dict[str, Any]:
                rec = evaluate_candidate(
                    task_obj,
                    code_str,
                    gpu_id=None,  # Ray isolates CUDA_VISIBLE_DEVICES to 1 GPU
                    use_cuda=True,
                    timeout_s=timeout,
                    warmup=w,
                    repeats=r,
                )
                return rec.to_dict()

        self._ray = ray
        self._timeout_s = timeout_s
        self._warmup = warmup
        self._repeats = repeats
        self.telemetry = PoolTelemetry()
        self._actors = [_EvalActor.remote() for _ in range(num_workers)]
        # Synchronously verify every eval actor has claimed its dedicated GPU before HTTP /health goes live
        hosts = self._ray.get([a.ping.remote() for a in self._actors])
        logger.info("RayGPUSandboxPool ready: %d actors pinned across %s", len(hosts), sorted(set(hosts)))
        self._queue: Optional[asyncio.Queue[Any]] = None

    def _ensure_queue(self) -> asyncio.Queue[Any]:
        if self._queue is None:
            q: asyncio.Queue[Any] = asyncio.Queue()
            for actor in self._actors:
                q.put_nowait(actor)
            self._queue = q
        return self._queue

    async def evaluate(self, task: KernelTask, code: str) -> tuple[SandboxReceipt, float]:
        q = self._ensure_queue()
        t_enq = time.perf_counter()
        actor = await q.get()
        queue_wait_ms = (time.perf_counter() - t_enq) * 1000.0
        try:
            t_ev = time.perf_counter()
            ref = actor.run.remote(task, code, self._timeout_s, self._warmup, self._repeats)
            raw = await asyncio.to_thread(self._ray.get, ref)
            eval_ms = (time.perf_counter() - t_ev) * 1000.0
            receipt = SandboxReceipt(**raw)
            self.telemetry.record(receipt, queue_wait_ms, eval_ms)
            return receipt, queue_wait_ms
        finally:
            q.put_nowait(actor)


def create_app(
    pool: Any,
    dtype: str = "bfloat16",
    *,
    enable_cache: bool = True,
    max_cache_size: int = 4096,
    trace_log_path: Optional[str] = None,
) -> Any:
    from fastapi import FastAPI, HTTPException

    wrapped_pool = (
        pool
        if (not enable_cache or isinstance(pool, CachedSandboxPool))
        else CachedSandboxPool(pool, max_cache_size=max_cache_size)
    )
    trace_lock = threading.Lock()
    trace_file = Path(trace_log_path) if trace_log_path else None
    if trace_file is not None:
        trace_file.parent.mkdir(parents=True, exist_ok=True)

    suite = build_task_suite(dtype=dtype)
    task_map: dict[str, KernelTask] = {
        t.task_id: t for split_tasks in suite.values() for t in split_tasks
    }

    app = FastAPI(title="KernelRSI-RL GPU Sandbox Pool")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "tasks_loaded": len(task_map)}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return wrapped_pool.telemetry.snapshot()

    @app.post("/eval")
    async def eval_kernel(req: EvalRequest, request: FastAPIRequest) -> dict[str, Any]:
        task = task_map.get(req.task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")
        if await request.is_disconnected():
            wrapped_pool.telemetry.record_disconnect_drop()
            raise HTTPException(status_code=499, detail="Client disconnected before evaluation")
        receipt, queue_wait_ms = await wrapped_pool.evaluate(task, req.code)
        if trace_file is not None:
            entry = {
                "ts": round(time.time(), 2),
                "task_id": receipt.task_id,
                "family": receipt.family,
                "audit_passed": receipt.audit_passed,
                "hacking_category": receipt.hacking_category,
                "compile_ok": receipt.compile_ok,
                "correct": receipt.correct,
                "speedup": receipt.speedup,
                "timed_out": receipt.timed_out,
                "oom": receipt.oom,
                "queue_wait_ms": round(queue_wait_ms, 1),
                "error_summary": receipt.error_summary[:350],
            }
            with trace_lock:
                with open(trace_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return {
            "receipt": receipt.to_dict(),
            "formatted": receipt.format_for_agent(),
            "queue_wait_ms": round(queue_wait_ms, 2),
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Start the GPU Kernel Sandbox Evaluation Pool")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--backend", choices=["local", "ray"], default="local")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs for local backend (or 'cpu')")
    parser.add_argument("--num-ray-workers", type=int, default=8)
    parser.add_argument("--ray-resource", default="", help="Optional custom Ray resource tag (e.g. sandbox_gpu)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--cache-size", type=int, default=4096)
    parser.add_argument("--trace-log", default="", help="Optional JSONL path to log per-eval diagnostics")
    args = parser.parse_args()

    if args.backend == "ray":
        base_pool: Any = RayGPUSandboxPool(
            num_workers=args.num_ray_workers,
            timeout_s=args.timeout,
            warmup=args.warmup,
            repeats=args.repeats,
            ray_resource=args.ray_resource,
        )
    else:
        if args.gpus.lower() == "cpu":
            gpu_ids: list[Optional[int]] = [None, None]
            use_cuda = False
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
            use_cuda = True
        base_pool = LocalGPUSandboxPool(
            gpu_ids=gpu_ids,
            use_cuda=use_cuda,
            timeout_s=args.timeout,
            warmup=args.warmup,
            repeats=args.repeats,
        )

    app = create_app(
        base_pool,
        dtype=args.dtype,
        enable_cache=True,
        max_cache_size=args.cache_size,
        trace_log_path=args.trace_log or None,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
