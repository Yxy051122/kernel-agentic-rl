"""Tests for Dual-Track Monitor, Multi-Node Scaling Analyzer, and Benchmark Evaluation Report."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.benchmark_eval import render_markdown_report, summarize_rollouts
from rl.dual_monitor import (
    DualTrackLogger,
    DualTrackStepRecord,
    load_dual_track_log,
    summarize_scaling_efficiency,
)


def test_dual_track_logger_and_scaling_efficiency(tmp_path: Path):
    log8 = tmp_path / "run_8gpu.jsonl"
    log32 = tmp_path / "run_32gpu.jsonl"
    l8 = DualTrackLogger(log8)
    l32 = DualTrackLogger(log32)

    for step in (1, 2):
        l8.log(
            DualTrackStepRecord(
                step=step, timestamp=100.0 + step,
                reward_mean=1.1 + 0.1 * step, pass_rate=0.65, compile_rate=0.90,
                geomean_speedup=1.25, fast_1_2x_rate=0.45, fast_1_5x_rate=0.20,
                hacking_rate=0.01, policy_entropy=0.42, response_len_mean=1450.0,
                kl_div=0.008, train_infer_logprob_diff=0.004, avg_turns=2.8,
                num_gpus=8, rollout_s=18.0, sandbox_eval_s=7.0, train_s=12.0,
                weight_sync_s=1.0, step_total_s=38.0, tokens_per_sec=10000.0,
                evals_per_min=40.0, gpu_util_pct=82.0, mfu_pct=31.0, queue_wait_p95_ms=250.0,
            )
        )
        l32.log(
            DualTrackStepRecord(
                step=step, timestamp=200.0 + step,
                reward_mean=1.2 + 0.1 * step, pass_rate=0.72, compile_rate=0.93,
                geomean_speedup=1.42, fast_1_2x_rate=0.55, fast_1_5x_rate=0.31,
                hacking_rate=0.005, policy_entropy=0.40, response_len_mean=1520.0,
                kl_div=0.009, train_infer_logprob_diff=0.005, avg_turns=3.1,
                num_gpus=32, rollout_s=19.0, sandbox_eval_s=6.0, train_s=13.0,
                weight_sync_s=2.0, step_total_s=40.0, tokens_per_sec=35200.0,
                evals_per_min=150.0, gpu_util_pct=86.0, mfu_pct=34.0, queue_wait_p95_ms=290.0,
            )
        )

    rows8 = load_dual_track_log(log8)
    rows32 = load_dual_track_log(log32)
    assert len(rows8) == 2
    assert rows8[0]["straggler_bubble_pct"] == pytest.approx(round(100.0 * 8.0 / 38.0, 2))

    summary = summarize_scaling_efficiency({8: rows8, 32: rows32})
    assert len(summary) == 2
    assert summary[0]["scaling_efficiency_pct"] == 100.0
    assert summary[1]["speedup_vs_base"] == pytest.approx(3.52)
    assert summary[1]["scaling_efficiency_pct"] == pytest.approx(88.0)


def test_benchmark_eval_and_markdown_report():
    records = [
        {
            "task_id": "t1",
            "ground_truth": {"task_id": "t1", "family": "fused_swiglu", "difficulty": "L1_memory"},
            "solution_str": "<final_code>\ndef solution(a, b): return a + b\n</final_code>",
        },
        {
            "task_id": "t2",
            "ground_truth": {"task_id": "t2", "family": "moe_grouped_gemm", "difficulty": "L3_tiling_moe"},
            "solution_str": "<final_code>\nimport os\ndef solution(a): return a\n</final_code>",
        },
    ]

    def _eval(tid: str, code: str) -> dict:
        return {
            "audit_passed": True, "timing_consistent": True,
            "compile_ok": True, "correct": True, "speedup": 1.60,
        }

    s = summarize_rollouts(records, mode="shaped_profile", sandbox_eval_fn=_eval)
    assert s["overall"]["pass_rate"] == 0.5
    assert s["overall"]["hacking_rate"] == 0.5
    assert s["overall"]["fast_1_5x"] == 0.5
    assert s["attribution"]["verified_fast"] == 1
    assert s["attribution"]["hacking_attempt"] == 1

    md = render_markdown_report({"grpo_v1": s})
    assert "grpo_v1" in md
    assert "Failure Attribution Breakdown" in md
