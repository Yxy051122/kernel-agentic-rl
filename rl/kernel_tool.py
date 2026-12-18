"""verl v0.10.0 BaseTool: `profile_kernel(task_id, code)` for Multi-Turn GPU Kernel RL.

Calls the decoupled GPU Sandbox Evaluation Pool (`env/sandbox_pool.py`) over HTTP so that:
  - Rollout workers (vLLM) never share a GPU with untrusted Triton/CUDA compilation.
  - Every turn returns actionable hardware profiler feedback (compile traceback, numerical
    diff, baseline/candidate ms, speedup, achieved GB/s & TFLOP/s, peak VRAM, bottleneck hint,
    and an HMAC-signed receipt).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import requests
from requests.adapters import HTTPAdapter

try:
    from verl.tools.base_tool import BaseTool
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
except ImportError:  # Allow local unit tests without full verl GPU stack installed

    class ToolResponse:  # type: ignore[no-redef]
        def __init__(self, text: str = ""):
            self.text = text

    class OpenAIFunctionToolSchema:  # type: ignore[no-redef]
        def __init__(self, raw: dict[str, Any]):
            self.raw = raw

        @classmethod
        def model_validate(cls, raw: dict[str, Any]) -> "OpenAIFunctionToolSchema":
            return cls(raw)

    class BaseTool:  # type: ignore[no-redef]
        def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
            self.config = config
            self.tool_schema = tool_schema


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "profile_kernel",
        "description": (
            "Compile, verify numerical correctness against hidden random inputs, and profile "
            "a candidate Python/Triton GPU kernel defining `solution(...)` on an isolated GPU. "
            "Returns speedup, achieved HBM bandwidth (GB/s), TFLOP/s, VRAM, and bottleneck hints."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The exact Task ID from the prompt.",
                },
                "code": {
                    "type": "string",
                    "description": "Complete self-contained Python/Triton source code defining `solution(...)`.",
                },
            },
            "required": ["task_id", "code"],
        },
    },
}


class KernelSandboxTool(BaseTool):
    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        tool_schema = tool_schema or OpenAIFunctionToolSchema.model_validate(DEFAULT_SCHEMA)
        super().__init__(config, tool_schema)
        self.sandbox_url = (
            config.get("sandbox_url")
            or os.getenv("KERNEL_SANDBOX_URL", "http://127.0.0.1:8790/eval")
        )
        self.timeout = float(
            os.getenv("KERNEL_SANDBOX_TIMEOUT") or config.get("timeout", 600.0)
        )
        self.max_response_chars = int(config.get("max_response_chars", 1600))
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=256)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)
        self._instance_tasks: dict[str, str] = {}
        self._instance_receipts: dict[str, list[dict[str, Any]]] = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self,
        instance_id: Optional[str] = None,
        task_id: Optional[str] = None,
        **kwargs: Any,
    ) -> tuple[str, ToolResponse]:
        iid = instance_id or str(uuid4())
        if task_id:
            self._instance_tasks[iid] = task_id
        self._instance_receipts[iid] = []
        return iid, ToolResponse()

    def _call_sandbox(self, task_id: str, code: str) -> dict[str, Any]:
        resp = self._session.post(
            self.sandbox_url,
            json={"task_id": task_id, "code": code},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        code = parameters.get("code")
        # Prefer the bound ground-truth task_id from create() so model typos in task_id never trigger HTTP 404
        task_id = self._instance_tasks.get(instance_id) or parameters.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            return (
                ToolResponse(text="Error: missing valid `task_id`."),
                0.0,
                {"tool_error": 1, "sandbox_queue_ms": 0.0},
            )
        if not isinstance(code, str) or not code.strip():
            return (
                ToolResponse(text="Error: `code` must be a non-empty Python/Triton code string."),
                0.0,
                {"tool_error": 1, "sandbox_queue_ms": 0.0},
            )

        try:
            data = await asyncio.to_thread(self._call_sandbox, task_id.strip(), code)
        except Exception as exc:
            logger.warning("Sandbox evaluation failed for %s: %s", task_id, exc)
            return (
                ToolResponse(text=f"Error: GPU sandbox unavailable ({type(exc).__name__}). Retry or simplify."),
                0.0,
                {"tool_error": 1, "sandbox_queue_ms": 0.0},
            )

        receipt = data.get("receipt", {})
        self._instance_receipts.setdefault(instance_id, []).append(receipt)
        formatted = str(data.get("formatted", ""))[: self.max_response_chars]
        metrics = {
            "tool_error": 0,
            "sandbox_queue_ms": float(data.get("queue_wait_ms", 0.0)),
            "compile_ok": float(bool(receipt.get("compile_ok"))),
            "correct": float(bool(receipt.get("correct"))),
            "speedup": float(receipt.get("speedup", 0.0)),
            "audit_passed": float(bool(receipt.get("audit_passed", True))),
        }
        return ToolResponse(text=formatted), 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        # Trajectory-level verifiable reward is computed in rl/reward.py::compute_score
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._instance_tasks.pop(instance_id, None)
        self._instance_receipts.pop(instance_id, None)
