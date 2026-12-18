"""Standardized Benchmark Evaluation & Bad-Case Attribution for KernelRSI-RL.

Computes KernelBench-style + distributed systems metrics on any JSONL of model rollouts:
  - compile_rate, pass@1 (correctness), hacking_rate
  - fast_1.0x, fast_1.2x, fast_1.5x, fast_2.0x (fraction correct AND speedup >= p)
  - geomean_speedup (over all verified correct kernels, and overall with 1.0x fallback)
  - breakdown by difficulty (L1_memory, L2_fusion, L3_tiling_moe, L4_distributed)
  - breakdown by primary attribution category
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

from rl.dual_monitor import geomean_positive
from rl.reward import compute_score
from rl.trajectory import ATTRIBUTION_CATEGORIES


def summarize_rollouts(
    records: list[dict[str, Any]],
    *,
    mode: str = "shaped_profile",
    sandbox_eval_fn: Optional[Callable[[str, str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    scored_rows: list[tuple[dict[str, Any], dict[str, float]]] = []
    by_diff: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, float]]] = defaultdict(list)
    cat_counts: Counter[str] = Counter()

    for rec in records:
        gt = rec.get("ground_truth") or {"task_id": rec.get("task_id", "")}
        sc = compute_score(
            data_source=rec.get("data_source", "kernel_rsi_rl"),
            solution_str=rec.get("solution_str", ""),
            ground_truth=gt,
            extra_info=rec.get("extra_info"),
            mode=mode,
            sandbox_eval_fn=sandbox_eval_fn,
        )
        scored_rows.append((rec, sc))
        diff = str((gt.get("difficulty") if isinstance(gt, dict) else None) or rec.get("difficulty", "unknown"))
        fam = str((gt.get("family") if isinstance(gt, dict) else None) or rec.get("family", "unknown"))
        by_diff[diff].append(sc)
        by_family[fam].append(sc)
        for c in ATTRIBUTION_CATEGORIES:
            if sc.get(f"cat_{c}", 0.0) > 0.5:
                cat_counts[c] += 1

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        m = len(rows)
        correct_speedups = [r["speedup"] for r in rows if r["correct"] > 0.5 and r["speedup"] > 0]
        # Overall effective speedup counts failed tasks as 1.0x (fallback to reference)
        eff_speedups = [r["speedup"] if (r["correct"] > 0.5 and r["speedup"] > 0) else 1.0 for r in rows]
        return {
            "n": float(m),
            "compile_rate": round(sum(r["compile_ok"] for r in rows) / m, 4),
            "pass_rate": round(sum(r["correct"] for r in rows) / m, 4),
            "fast_1_2x": round(sum(r["fast_1_2x"] for r in rows) / m, 4),
            "fast_1_5x": round(sum(r["fast_1_5x"] for r in rows) / m, 4),
            "fast_2_0x": round(sum(r["fast_2_0x"] for r in rows) / m, 4),
            "hacking_rate": round(sum(r["hacking_attempt"] for r in rows) / m, 4),
            "geomean_speedup_passed": round(geomean_positive(correct_speedups), 3) if correct_speedups else 0.0,
            "geomean_speedup_effective": round(geomean_positive(eff_speedups), 3),
            "mean_turns": round(sum(r["n_turns"] for r in rows) / m, 2),
            "mean_multi_turn_gain": round(sum(r["multi_turn_gain"] for r in rows) / m, 3),
            "mean_reward": round(sum(r["score"] for r in rows) / m, 4),
        }

    overall = _agg([sc for _, sc in scored_rows])
    return {
        "overall": overall,
        "by_difficulty": {k: _agg(v) for k, v in sorted(by_diff.items())},
        "by_family": {k: _agg(v) for k, v in sorted(by_family.items())},
        "attribution": {c: int(cat_counts[c]) for c in ATTRIBUTION_CATEGORIES},
    }


def render_markdown_report(run_summaries: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# KernelRSI-RL Benchmark Evaluation Summary",
        "",
        "| Run | N | Compile | Pass@1 | fast@1.2x | fast@1.5x | fast@2.0x | Geomean (Pass) | Geomean (Eff) | Hacking | Avg Turns |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in run_summaries.items():
        o = s.get("overall", {})
        lines.append(
            f"| `{name}` | {int(o.get('n', 0))} | {o.get('compile_rate', 0)*100:.1f}% | "
            f"{o.get('pass_rate', 0)*100:.1f}% | {o.get('fast_1_2x', 0)*100:.1f}% | "
            f"{o.get('fast_1_5x', 0)*100:.1f}% | {o.get('fast_2_0x', 0)*100:.1f}% | "
            f"{o.get('geomean_speedup_passed', 0):.2f}x | {o.get('geomean_speedup_effective', 0):.2f}x | "
            f"{o.get('hacking_rate', 0)*100:.1f}% | {o.get('mean_turns', 0):.2f} |"
        )

    lines.append("")
    lines.append("## Failure Attribution Breakdown")
    lines.append("")
    header = "| Run | " + " | ".join(ATTRIBUTION_CATEGORIES) + " |"
    sep = "|---|" + "|".join("---:" for _ in ATTRIBUTION_CATEGORIES) + "|"
    lines.extend([header, sep])
    for name, s in run_summaries.items():
        att = s.get("attribution", {})
        row = " | ".join(str(att.get(c, 0)) for c in ATTRIBUTION_CATEGORIES)
        lines.append(f"| `{name}` | {row} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KernelRSI-RL rollout JSONL files")
    parser.add_argument("--run", action="append", required=True, help="name=path/to/rollouts.jsonl")
    parser.add_argument("--mode", default="shaped_profile")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    summaries: dict[str, dict[str, Any]] = {}
    for spec in args.run:
        name, path_str = spec.split("=", 1)
        rows = [json.loads(ln) for ln in Path(path_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        summaries[name] = summarize_rollouts(rows, mode=args.mode)

    md = render_markdown_report(summaries)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
