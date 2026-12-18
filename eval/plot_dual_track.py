"""Generate Dual-Track (Algorithm + System Scaling) Curves from JSONL Logs."""

from __future__ import annotations

import argparse
from pathlib import Path

from rl.dual_monitor import load_dual_track_log, summarize_scaling_efficiency


def plot_dual_track(runs: dict[str, Path], out_png: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    palette = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED"]

    for idx, (label, path) in enumerate(runs.items()):
        rows = load_dual_track_log(path)
        if not rows:
            continue
        color = palette[idx % len(palette)]
        steps = [r["step"] for r in rows]

        axes[0, 0].plot(steps, [r["geomean_speedup"] for r in rows], label=label, color=color, lw=2)
        axes[0, 1].plot(steps, [r["pass_rate"] * 100 for r in rows], label=label, color=color, lw=2)
        axes[1, 0].plot(steps, [r["policy_entropy"] for r in rows], label=label, color=color, lw=2)
        axes[1, 1].plot(steps, [r["tokens_per_sec"] for r in rows], label=label, color=color, lw=2)

    axes[0, 0].set_title("Algorithm Track: Verified Geomean Speedup (x)")
    axes[0, 0].set_ylabel("Speedup (x)")
    axes[0, 1].set_title("Algorithm Track: Pass@1 Correctness (%)")
    axes[0, 1].set_ylabel("Pass@1 (%)")
    axes[1, 0].set_title("Stability Track: Policy Entropy")
    axes[1, 0].set_ylabel("Entropy")
    axes[1, 1].set_title("System Track: Cluster Throughput (tok/s)")
    axes[1, 1].set_ylabel("Tokens / sec")

    for ax in axes.flat:
        ax.set_xlabel("RL Step")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dual-track RL & scaling curves")
    parser.add_argument("--run", action="append", required=True, help="label=path/to/dual_track.jsonl")
    parser.add_argument("--out", default="docs/dual_track_curves.png")
    args = parser.parse_args()

    runs = {}
    by_gpus = {}
    for spec in args.run:
        label, p = spec.split("=", 1)
        path = Path(p)
        runs[label] = path
        rows = load_dual_track_log(path)
        if rows:
            by_gpus[int(rows[0].get("num_gpus", 8))] = rows

    plot_dual_track(runs, Path(args.out))
    if len(by_gpus) >= 2:
        print("Scaling summary:", summarize_scaling_efficiency(by_gpus))


if __name__ == "__main__":
    main()
