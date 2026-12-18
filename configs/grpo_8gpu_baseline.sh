#!/usr/bin/env bash
# Stage 1: Single-Node 8-GPU Multi-Turn Kernel Agentic RL Baseline (verl + FSDP + vLLM)
#
# Layout on 1x 8-GPU node (H100 / H200):
#   - GPUs 0..3 (4 GPUs): verl FSDP trainer + vLLM multi-turn rollout (colocated)
#   - GPUs 4..7 (4 GPUs): dedicated isolated GPU Sandbox Pool with LRU + single-flight dedup
#
# Usage:
#   REWARD_MODE=shaped_profile MAX_TURNS=4 bash configs/grpo_8gpu_baseline.sh
set -xeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERL_DIR="${VERL_DIR:-$HOME/verl}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}"
REWARD_MODE="${REWARD_MODE:-shaped_profile}"       # speedup_only | shaped_profile | hacking_strict
MAX_TURNS="${MAX_TURNS:-4}"                        # 1 (single-turn ablation) vs 4 (multi-turn)
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
SANDBOX_PORT="${SANDBOX_PORT:-8790}"
SANDBOX_GPUS="${SANDBOX_GPUS:-4,5,6,7}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
NGPUS_TRAIN="${NGPUS_TRAIN:-4}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-krl-8gpu-${REWARD_MODE}-t${MAX_TURNS}}"

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/checkpoints/$EXPERIMENT_NAME" "$OUT_DIR/val_generations/$EXPERIMENT_NAME"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export KERNEL_SANDBOX_URL="http://127.0.0.1:${SANDBOX_PORT}/eval"
export VERL_FILE_LOGGER_PATH="$OUT_DIR/logs/${EXPERIMENT_NAME}.jsonl"

# 1. Prepare dataset if missing
if [ ! -f "$DATA_DIR/train.parquet" ]; then
  python3 -m env.prepare_dataset --out-dir "$DATA_DIR" --dtype bfloat16 --repeat-train 8
fi

# 2. Launch dedicated isolated GPU sandbox evaluation pool
python3 -m env.sandbox_pool \
  --host 127.0.0.1 \
  --port "$SANDBOX_PORT" \
  --backend local \
  --gpus "$SANDBOX_GPUS" \
  --timeout 45 > "$OUT_DIR/logs/${EXPERIMENT_NAME}_sandbox.log" 2>&1 &
SANDBOX_PID=$!
trap 'kill $SANDBOX_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${SANDBOX_PORT}/health" >/dev/null; then
    break
  fi
  sleep 1
done

# 3. Launch verl GRPO multi-turn RL on TRAIN_GPUS
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python3 -m verl.trainer.main_ppo \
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
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="$KL_LOSS_COEF" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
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
  trainer.validation_data_dir="$OUT_DIR/val_generations/$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NGPUS_TRAIN" \
  trainer.nnodes=1 \
  trainer.val_before_train=True \
  trainer.test_freq=10 \
  trainer.save_freq=30 \
  trainer.total_training_steps="$TOTAL_STEPS" \
  "$@" 2>&1 | tee "$OUT_DIR/logs/${EXPERIMENT_NAME}.console.log"
