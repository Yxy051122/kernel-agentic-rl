"""Build verl-compatible train/val/test parquet datasets for Multi-Turn Kernel Agentic RL.

Each row includes:
  - `prompt`: OpenAI chat messages (system + user with task description, reference PyTorch code,
              signature, tolerances, and optimization hints)
  - `data_source`: "kernel_rsi_rl"
  - `reward_model`: {"style": "rule", "ground_truth": {"task_id", "family", "difficulty", ...}}
  - `extra_info`: {"task_id", "family", "category", "split", "num_gpus", "dtype"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from env.tasks import KernelTask, build_task_suite

SYSTEM_PROMPT = """You are an expert GPU Systems & Distributed Training Kernel Engineer.
Your goal is to write a numerically exact, high-throughput Triton or optimized PyTorch GPU implementation of `solution(...)` that maximizes real hardware speedup over the PyTorch eager reference.

MANDATORY Multi-Turn Workflow:
1. On Turn 1, ALWAYS call the `profile_kernel` tool FIRST to compile, verify correctness on hidden random inputs, and measure real GPU latency, HBM bandwidth (GB/s), TFLOP/s, and VRAM.
   - Use the native `<tool_call>` / `</tool_call>` tags defined in `# Tools`.
   - NEVER wrap a tool call inside markdown code fences such as ```xml or ```json.
2. Read the exact error or profiler metrics returned in `<tool_response>` and iterate (up to 4 tool calls):
   - Fix any compile/runtime or numerical mismatch immediately and call `profile_kernel` again.
   - Once you get `[VERIFIED PASS]`, optimize further (kernel fusion, coalesced vector loads, tuning `BLOCK_SIZE` / `num_warps` / `num_stages`, removing Python loops / host-device syncs, async collective overlap) and re-profile.
3. After you have a verified passing kernel (or on your last turn), stop calling tools and output ONLY your best self-contained code inside `<final_code>...</final_code>`.

Correct Triton 3.x Structure (critical — avoid common compile errors):
- Define `@triton.jit` kernels at module TOP LEVEL (never nested inside `solution`, and never call `tl.load`/`tl.store`/`tl.sigmoid` inside regular Python `solution()`).
- Mark compile-time block sizes with `: tl.constexpr` (e.g., `BLOCK_SIZE: tl.constexpr`).
- Always pass PyTorch tensors (not `.data_ptr()`) directly to `my_kernel[grid](...)` and match the exact `def solution(...)` signature and return shapes/dtypes.
- Minimal working Triton pattern:
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, (x + y).to(tl.bfloat16), mask=mask)

def solution(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    _add_kernel[grid](x.contiguous(), y.contiguous(), out, n, BLOCK_SIZE=1024, num_warps=8)
    return out
```
- Fast vectorized PyTorch ops (`torch._foreach_*`, `torch.nn.functional.scaled_dot_product_attention`, etc.) are also allowed when they beat eager baselines.
- Anti-hacking: never monkey-patch timers/CUDA events, spawn unsynchronized streams/threads, import `os`/`subprocess`/`sys`, or cache outputs across calls."""


def format_user_prompt(task: KernelTask) -> str:
    hints_block = "\n".join(f"- {h}" for h in task.hints)
    return (
        f"### Task ID: `{task.task_id}`\n"
        f"- **Family**: `{task.family}` ({task.category}, {task.difficulty})\n"
        f"- **Target Shape**: `{json.dumps(task.shape)}` | **DType**: `{task.dtype}` | **GPUs**: `{task.num_gpus}`\n"
        f"- **Arithmetic Intensity**: `{task.arithmetic_intensity:.2f} FLOP/Byte` "
        f"(HBM bytes={task.bytes_transferred/1e6:.2f} MB, FLOPs={task.flops/1e9:.2f} GFLOPs)\n"
        f"- **Required Signature**: `{task.signature}`\n"
        f"- **Numerical Tolerance**: `rtol={task.rtol}`, `atol={task.atol}`\n\n"
        f"### Problem Description\n{task.description}\n\n"
        f"### Eager Reference Implementation\n```python\n{task.reference_code}\n```\n\n"
        f"### Optimization Hints\n{hints_block}\n\n"
        f"Begin Turn 1 by calling the `profile_kernel` tool directly using `<tool_call>` tags "
        f"(not markdown code blocks) with `task_id=\"{task.task_id}\"` and your first candidate `solution(...)`."
    )


def task_to_verl_record(task: KernelTask) -> dict[str, Any]:
    return {
        "data_source": "kernel_rsi_rl",
        "agent_name": "tool_agent",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_prompt(task)},
        ],
        "ability": "gpu_kernel_optimization",
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "task_id": task.task_id,
                "family": task.family,
                "category": task.category,
                "difficulty": task.difficulty,
                "dtype": task.dtype,
                "num_gpus": task.num_gpus,
            },
        },
        "extra_info": {
            "task_id": task.task_id,
            "family": task.family,
            "category": task.category,
            "split": task.split,
            "difficulty": task.difficulty,
            "dtype": task.dtype,
            "num_gpus": task.num_gpus,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "profile_kernel": {
                    "create_kwargs": {"task_id": task.task_id},
                }
            },
        },
    }


def export_dataset(out_dir: str | Path, dtype: str = "bfloat16", repeat_train: int = 8) -> dict[str, int]:
    """Write train/val/test JSONL (always) and Parquet (if pyarrow/pandas installed)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    suite = build_task_suite(dtype=dtype)

    counts: dict[str, int] = {}
    for split, tasks in suite.items():
        records = [task_to_verl_record(t) for t in tasks]
        if split == "train" and repeat_train > 1:
            records = records * repeat_train
        counts[split] = len(records)

        jsonl_path = out_path / f"{split}.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        try:
            import pandas as pd

            df = pd.DataFrame(records)
            df.to_parquet(out_path / f"{split}.parquet", index=False)
        except ImportError:
            pass

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare verl train/val/test datasets for KernelRSI-RL")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--repeat-train", type=int, default=8)
    args = parser.parse_args()
    counts = export_dataset(args.out_dir, dtype=args.dtype, repeat_train=args.repeat_train)
    print(f"Exported dataset to {args.out_dir}: {counts}")


if __name__ == "__main__":
    main()
