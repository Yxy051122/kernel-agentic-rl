#!/usr/bin/env bash
# Stage 2: Multi-Node 32/64-GPU Agentic RL with Dedicated Ray GPU Sandbox Pool
#
# Designed to run inside a multi-node Ray cluster (e.g., 4x8=32 GPUs or 8x8=64 GPUs):
#   - Dedicated Ray Eval Sandbox Pool: `NUM_SANDBOX_GPUS` GPUs (e.g., 8 or 16 GPUs) pinned
#     1-actor-per-GPU via `env.sandbox_pool --backend ray` for jitter-free high-concurrency eval.
#   - Policy Trainer + Rollout Cluster: `TRAIN_NNODES x 8` GPUs (e.g., 3x8=24 or 6x8=48 GPUs)
#     connected over RDMA/EFA.
set -xeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/mnt/krl_data}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Coder-14B-Instruct}"
REWARD_MODE="${REWARD_MODE:-shaped_profile}"
MAX_TURNS="${MAX_TURNS:-4}"
TRAIN_NNODES="${TRAIN_NNODES:-3}"                  # e.g. 3 nodes (24 GPUs) train/rollout + 1 node (8 GPUs) eval = 32 GPUs
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
NUM_SANDBOX_GPUS="${NUM_SANDBOX_GPUS:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
TOTAL_STEPS="${TOTAL_STEPS:-200}"
SANDBOX_PORT="${SANDBOX_PORT:-8790}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-krl-${TRAIN_NNODES}n-${REWARD_MODE}-t${MAX_TURNS}}"

mkdir -p "$DATA_DIR" "$OUT_DIR/logs" "$OUT_DIR/checkpoints/$EXPERIMENT_NAME"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 1. Build dataset onto fast /mnt scratch
python3 -m env.prepare_dataset --out-dir "$DATA_DIR" --dtype bfloat16 --repeat-train 16

# 2. Start Ray-backed distributed GPU sandbox pool (each Ray actor owns 1 exclusive GPU)
DRIVER_IP="$(hostname -I | awk '{print $1}')"
export KERNEL_SANDBOX_URL="http://${DRIVER_IP}:${SANDBOX_PORT}/eval"

python3 -m env.sandbox_pool \
  --host 0.0.0.0 \
  --port "$SANDBOX_PORT" \
  --backend ray \
  --num-ray-workers "$NUM_SANDBOX_GPUS" \
  --timeout 45 > "$OUT_DIR/logs/${EXPERIMENT_NAME}_ray_sandbox.log" 2>&1 &
SANDBOX_PID=$!
trap 'kill $SANDBOX_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${SANDBOX_PORT}/health" >/dev/null; then
    break
  fi
  sleep 2
done

# 3. Launch multi-node verl GRPO (DAPO asymmetric clip + low_var_kl + dynamic bsz)
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA_DIR/train.parquet" \
  data.val_files="$DATA_DIR/val.parquet" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.max_prompt_length=2048 \
  data.max_response_length=6144 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
  actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$REPO_DIR/configs/tool_kernel_sandbox.yaml" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=1600 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  reward.custom_reward_function.path="$REPO_DIR/rl/reward.py" \
  reward.custom_reward_function.name=compute_score \
  +reward.custom_reward_function.reward_kwargs.mode="$REWARD_MODE" \
  trainer.critic_warmup=0 \
  trainer.logger='["console","file","tensorboard"]' \
  trainer.project_name=kernel-agentic-rl \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.default_local_dir="$OUT_DIR/checkpoints/$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPUS_PER_NODE" \
  trainer.nnodes="$TRAIN_NNODES" \
  trainer.val_before_train=True \
  trainer.test_freq=10 \
  trainer.save_freq=40 \
  trainer.total_training_steps="$TOTAL_STEPS" \
  +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="$PYTHONPATH" \
  +ray_kwargs.ray_init.runtime_env.env_vars.KERNEL_SANDBOX_URL="$KERNEL_SANDBOX_URL" \
  "$@" 2>&1 | tee "$OUT_DIR/logs/${EXPERIMENT_NAME}.console.log"
