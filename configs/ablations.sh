#!/usr/bin/env bash
# Stage 3: Controlled Algorithm Ablation Matrix (can be launched in parallel across nodes)
#
# Ablation 1 (Turn Horizon):  single-turn (MAX_TURNS=1) vs multi-turn profiler feedback (MAX_TURNS=4)
# Ablation 2 (Reward Design): speedup_only vs shaped_profile vs hacking_strict
# Ablation 3 (Clip / KL):     symmetric PPO clip (0.2/0.2) vs DAPO clip-higher (0.2/0.28)
set -euo pipefail

ARM="${1:-help}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$ARM" in
  A1_single_turn)
    REWARD_MODE=shaped_profile MAX_TURNS=1 EXPERIMENT_NAME=abl-A1-single-turn \
      bash "$REPO_DIR/configs/grpo_8gpu_baseline.sh"
    ;;
  A2_multi_turn)
    REWARD_MODE=shaped_profile MAX_TURNS=4 EXPERIMENT_NAME=abl-A2-multi-turn \
      bash "$REPO_DIR/configs/grpo_8gpu_baseline.sh"
    ;;
  B1_speedup_only)
    REWARD_MODE=speedup_only MAX_TURNS=4 EXPERIMENT_NAME=abl-B1-speedup-only \
      bash "$REPO_DIR/configs/grpo_8gpu_baseline.sh"
    ;;
  B2_hacking_strict)
    REWARD_MODE=hacking_strict MAX_TURNS=4 EXPERIMENT_NAME=abl-B2-hacking-strict \
      bash "$REPO_DIR/configs/grpo_8gpu_baseline.sh"
    ;;
  C1_sym_clip)
    REWARD_MODE=shaped_profile MAX_TURNS=4 EXPERIMENT_NAME=abl-C1-sym-clip \
      bash "$REPO_DIR/configs/grpo_8gpu_baseline.sh" \
      actor_rollout_ref.actor.clip_ratio_low=0.2 \
      actor_rollout_ref.actor.clip_ratio_high=0.2
    ;;
  *)
    echo "Usage: bash configs/ablations.sh {A1_single_turn|A2_multi_turn|B1_speedup_only|B2_hacking_strict|C1_sym_clip}"
    exit 1
    ;;
esac
