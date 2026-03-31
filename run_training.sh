#!/bin/bash
# SimpleTIR multi-turn RL training — 1 node, 4x A100 80GB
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
export RUN_NAME=simpletir_7b
export WANDB_ENTITY=fairytale-boston-university

# ---------- Sandbox ----------
export SANDBOX_ENDPOINT=http://127.0.0.1:12345/faas/sandbox/

# ---------- Config ----------
export CONFIG_NAME=simpletir_trainer
# --train_dataset "simplelr_math_35/train deepscaler/train"
# create a terminal to start sandbox server first by running: uvicorn sandbox.sandbox_api:app --host 127.0.0.1 --port 12345 --workers 4

bash train.sh \
  --max_response_length 8000 \
  --max_prompt_length 16000 \
  --model_name Qwen2.5-3B \
  --max_turns 5 \
  --train_batch_size 64 \
  --ppo_mini_batch_size 32 \
  --val_sample_size 4 \
  --n_val 4 \
  --rollout_tp 2
