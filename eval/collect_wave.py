"""Collect completed RL runs, aggregate Algorithm + System metrics, and render docs/02_ablations.md.

Usage:
    python3 -m eval.collect_wave \
      --arm A2_multi_turn=/tmp/wave/A2 \
      --arm A1_single_turn=/tmp/wave/A1 \
      --arm B1_speedup_only=/tmp/wave/B1 \
      --arm B2_hacking_strict=/tmp/wave/B2 \
      --out-md docs/wave_summary.md
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def summarize_artifact_dir(art_dir: str | Path) -> dict[str, Any]:
    root = Path(art_dir)
    logs_dir = root / "logs"

    jsonl_files = sorted(
        p for p in logs_dir.glob("*.jsonl")
        if not p.name.endswith("_sandbox_traces.jsonl")
    )
    if not jsonl_files:
        raise FileNotFoundError(f"No training JSONL found under {logs_dir}")

    rows = [json.loads(ln) for ln in jsonl_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_rows = [r.get("data", r) for r in rows if "critic/score/mean" in r.get("data", r)]
    val_rows = [
        (r.get("step"), r.get("data", r))
        for r in rows
        if "val-aux/kernel_rsi_rl/score/mean@1" in r.get("data", r)
    ]

    stats_files = sorted(logs_dir.glob("*_sandbox_stats.json"))
    sandbox_stats = json.loads(stats_files[0].read_text(encoding="utf-8")) if stats_files else {}

    last_val_step, last_val = val_rows[-1] if val_rows else (None, {})
    first_val_step, first_val = val_rows[0] if val_rows else (None, {})

    steady_steps = [float(d["timing_s/step"]) for d in train_rows if "timing_s/step" in d and "timing_s/save_checkpoint" not in d]
    all_steps = [float(d["timing_s/step"]) for d in train_rows if "timing_s/step" in d]
    mfus = [float(d["perf/mfu/actor"]) * 100.0 for d in train_rows if "perf/mfu/actor" in d]

    return {
        "train_steps": len(train_rows),
        "val_step_start": first_val_step,
        "val_step_end": last_val_step,
        "val_compile_start": round(float(first_val.get("val-aux/kernel_rsi_rl/compile_ok/mean@1", 0.0)), 4),
        "val_compile_end": round(float(last_val.get("val-aux/kernel_rsi_rl/compile_ok/mean@1", 0.0)), 4),
        "val_pass_end": round(float(last_val.get("val-aux/kernel_rsi_rl/correct/mean@1", 0.0)), 4),
        "val_fast_1_2x_end": round(float(last_val.get("val-aux/kernel_rsi_rl/fast_1_2x/mean@1", 0.0)), 4),
        "val_fast_1_5x_end": round(float(last_val.get("val-aux/kernel_rsi_rl/fast_1_5x/mean@1", 0.0)), 4),
        "val_speedup_end": round(float(last_val.get("val-aux/kernel_rsi_rl/speedup/mean@1", 0.0)), 3),
        "val_verified_fast_end": round(float(last_val.get("val-aux/kernel_rsi_rl/cat_verified_fast/mean@1", 0.0)), 4),
        "val_hacking_end": round(float(last_val.get("val-aux/kernel_rsi_rl/hacking_attempt/mean@1", 0.0)), 4),
        "val_nturns_end": round(float(last_val.get("val-aux/kernel_rsi_rl/n_turns/mean@1", 0.0)), 2),
        "train_score_start": round(float(train_rows[0]["critic/score/mean"]), 4) if train_rows else 0.0,
        "train_score_end": round(float(train_rows[-1]["critic/score/mean"]), 4) if train_rows else 0.0,
        "train_score_max": round(max(float(d["critic/score/max"]) for d in train_rows), 3) if train_rows else 0.0,
        "entropy_end": round(float(train_rows[-1].get("actor/entropy", 0.0)), 4) if train_rows else 0.0,
        "steady_step_s": round(sum(steady_steps) / len(steady_steps), 1) if steady_steps else (
            round(sum(all_steps) / len(all_steps), 1) if all_steps else 0.0
        ),
        "mean_mfu_pct": round(sum(mfus) / len(mfus), 1) if mfus else 0.0,
        "sandbox_evals": int(sandbox_stats.get("total_requests", 0)),
        "sandbox_dedup_pct": round(float(sandbox_stats.get("dedup_rate", 0.0)) * 100.0, 1),
        "sandbox_timeouts": int(sandbox_stats.get("timeout_count", 0)),
        "sandbox_queue_p95_s": round(float(sandbox_stats.get("queue_wait_p95_ms", 0.0)) / 1000.0, 1),
    }


def render_wave_markdown(arms: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# KernelRSI-RL Parallel Wave Results",
        "",
        "## Algorithm Track (Validation & Training)",
        "",
        "| Arm | Steps | Val Compile (0→End) | Val Pass@1 | fast@1.2x | fast@1.5x | Verified Fast | Val Speedup | Hacking | Avg Turns | Train Score (Start→End / Max) | Entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in arms.items():
        lines.append(
            f"| `{name}` | {m['train_steps']} | {m['val_compile_start']*100:.1f}%→{m['val_compile_end']*100:.1f}% | "
            f"{m['val_pass_end']*100:.1f}% | {m['val_fast_1_2x_end']*100:.1f}% | {m['val_fast_1_5x_end']*100:.1f}% | "
            f"{m['val_verified_fast_end']*100:.1f}% | {m['val_speedup_end']:.2f}x | {m['val_hacking_end']*100:.1f}% | "
            f"{m['val_nturns_end']:.2f} | {m['train_score_start']:.3f}→{m['train_score_end']:.3f} ({m['train_score_max']:.2f}) | {m['entropy_end']:.3f} |"
        )

    lines.extend([
        "",
        "## System Track (Throughput, Sandbox Pool & MFU)",
        "",
        "| Arm | Steady Step (s) | Mean Actor MFU | Sandbox Evals | Dedup Rate | Queue P95 (s) | Timeouts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in arms.items():
        lines.append(
            f"| `{name}` | {m['steady_step_s']:.1f}s | {m['mean_mfu_pct']:.1f}% | "
            f"{m['sandbox_evals']} | {m['sandbox_dedup_pct']:.1f}% | {m['sandbox_queue_p95_s']:.1f}s | {m['sandbox_timeouts']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate RL artifact directories into Markdown report")
    parser.add_argument("--arm", action="append", required=True, help="name=/path/to/downloaded_artifacts")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    results = {}
    for spec in args.arm:
        name, path_str = spec.split("=", 1)
        results[name] = summarize_artifact_dir(path_str)

    md = render_wave_markdown(results)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
