"""Dual-Track (Algorithm + System) Telemetry Monitor & Multi-Node Scaling Analyzer.

Records every RL step across both tracks so a single experiment answers both:
  - Pure Algorithm Interview Questions (Reward, Pass@1, Geomean Speedup, Entropy,
    Response Length, KL, Train-Infer Logprob Mismatch, Staleness, Hacking Rate)
  - Algo-Infra Interview Questions (Rollout/Eval/Train/WeightSync time breakdown,
    Straggler Bubble %, Queue Wait P95, GPU Utilization, MFU, Multi-Node Scaling Efficiency)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class DualTrackStepRecord:
    step: int
    timestamp: float
    # --- Algorithm Track ---
    reward_mean: float
    pass_rate: float
    compile_rate: float
    geomean_speedup: float
    fast_1_2x_rate: float
    fast_1_5x_rate: float
    hacking_rate: float
    policy_entropy: float
    response_len_mean: float
    kl_div: float
    train_infer_logprob_diff: float
    avg_turns: float
    staleness_steps: float = 0.0
    # --- System Track ---
    num_gpus: int = 8
    rollout_s: float = 0.0
    sandbox_eval_s: float = 0.0
    train_s: float = 0.0
    weight_sync_s: float = 0.0
    step_total_s: float = 0.0
    tokens_per_sec: float = 0.0
    evals_per_min: float = 0.0
    gpu_util_pct: float = 0.0
    mfu_pct: float = 0.0
    queue_wait_p95_ms: float = 0.0

    @property
    def straggler_bubble_pct(self) -> float:
        """Fraction of step time spent idle/waiting outside active train + rollout compute."""
        if self.step_total_s <= 1e-6:
            return 0.0
        active = min(self.step_total_s, self.rollout_s + self.train_s)
        # In sync RL, sandbox_eval_s + weight_sync_s + overhead constitute non-compute bubble
        bubble = max(0.0, self.step_total_s - active)
        return round(100.0 * bubble / self.step_total_s, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["straggler_bubble_pct"] = self.straggler_bubble_pct
        return d


class DualTrackLogger:
    """Append-only JSONL logger for dual-track (Algorithm + System) RL telemetry."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: DualTrackStepRecord) -> None:
        data = record.to_dict()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")


def load_dual_track_log(log_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_scaling_efficiency(runs_by_gpus: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Compute weak/strong scaling efficiency across GPU counts (e.g. 8 -> 32 -> 64 GPUs)."""
    if not runs_by_gpus:
        return []
    ordered_gpus = sorted(runs_by_gpus.keys())
    base_gpus = ordered_gpus[0]

    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if key in r]
        return sum(vals) / len(vals) if vals else 0.0

    base_tps = max(_mean(runs_by_gpus[base_gpus], "tokens_per_sec"), 1e-6)
    summary: list[dict[str, Any]] = []
    for ngpu in ordered_gpus:
        rows = runs_by_gpus[ngpu]
        tps = _mean(rows, "tokens_per_sec")
        ideal_factor = ngpu / base_gpus
        actual_factor = tps / base_tps
        scaling_eff = 100.0 * actual_factor / ideal_factor
        summary.append(
            {
                "num_gpus": ngpu,
                "tokens_per_sec": round(tps, 1),
                "speedup_vs_base": round(actual_factor, 2),
                "scaling_efficiency_pct": round(scaling_eff, 1),
                "step_total_s": round(_mean(rows, "step_total_s"), 2),
                "rollout_s": round(_mean(rows, "rollout_s"), 2),
                "sandbox_eval_s": round(_mean(rows, "sandbox_eval_s"), 2),
                "train_s": round(_mean(rows, "train_s"), 2),
                "weight_sync_s": round(_mean(rows, "weight_sync_s"), 2),
                "mfu_pct": round(_mean(rows, "mfu_pct"), 1),
                "straggler_bubble_pct": round(_mean(rows, "straggler_bubble_pct"), 1),
                "final_geomean_speedup": round(float(rows[-1].get("geomean_speedup", 1.0)), 3) if rows else 1.0,
            }
        )
    return summary


def geomean_positive(values: list[float]) -> float:
    pos = [v for v in values if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def make_step_timestamp() -> float:
    return round(time.time(), 3)
