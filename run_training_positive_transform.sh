#!/bin/bash
# Positive Transform multi-turn RL training baseline.
# Uses the same naive infrastructure as run_training_naive.sh (all SimpleTIR stabilization
# tricks disabled) but replaces the standard PPO policy loss with the Positive Transform
# objective:
#   - During rollout: sample K alternative tokens y' (≠ y) at each response position
#   - During training: use the importance-weighted transformed objective
#       loss = advantages * mean_K[ w * clip(r_o, 1±δ) ]
#     where w = (1-p_y)/p_y, r_o = π(y')/π_old(y'), δ = ε * min(p_y/(1-p_y), 1)
#
# Disabled stabilization tricks (same as naive baseline for fair comparison):
#   - void turn masking      (mask_void_turns=False)
#   - tool output masking    (mask_tool_output=False)
#   - rejection sampling     (rejection_sample=False)
#   - batch balancing        (balance_batch=False)
#   - oversampling           (oversample_multiplier=1)
#
# tool_use=True and max_turns=5 are kept — multi-turn with tool use is preserved.
#
# Prerequisites:
#   1. Start sandbox server in a separate terminal:
#      conda activate verl_07
#      cd /projectnb/noc-lab/ylchen/SimpleTIR
#      uvicorn sandbox.sandbox_api:app --host 127.0.0.1 --port 12345 --workers 4
#
#   2. Download model (if not already done):
#      huggingface-cli download Qwen/Qwen2.5-7B --local-dir /projectnb/noc-lab/ylchen/models/Qwen2.5-7B

set -e

# ---------- Paths ----------
export MODEL_PATH=/projectnb/noc-lab/ylchen/models
export DATA_PATH=/projectnb/noc-lab/ylchen/SimpleTIR/datasets
export CHECKPOINT_PATH=/projectnb/noc-lab/ylchen/SimpleTIR/checkpoints
export LOG_PATH=/projectnb/noc-lab/ylchen/SimpleTIR/logs

# ---------- Cluster ----------
export NNODES=1
export GPUS_PER_NODE=4
export RESUME=False

# ---------- WandB ----------
export PROJECT_NAME=simpletir_reproduce
export RUN_NAME=positive_transform_3b
export WANDB_ENTITY=fairytale-boston-university

# ---------- Sandbox ----------
export SANDBOX_ENDPOINT=http://127.0.0.1:12345/faas/sandbox/

# ---------- Config ----------
export CONFIG_NAME=simpletir_trainer

bash train.sh \
  --max_response_length 8000 \
  --max_prompt_length 16000 \
  --model_name Qwen2.5-3B \
  --max_turns 5 \
  --train_batch_size 4 \
  --ppo_mini_batch_size 32 \
  --val_sample_size 4 \
  --n_val 4 \
  --rollout_tp 2 \
  --save_freq 100 \
  --mask_void_turns False \
  --mask_tool_output False \
  --rejection_sample False \
  --balance_batch False \
  --oversample 1 \
  --positive_transform True \
  --positive_transform_num_yprimes 10 \
