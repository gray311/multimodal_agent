#!/bin/bash
# ============================================================
# Launch Qwen3.5-4B online RL (GRPO) on mobile-gym inside the slime container.
#
# Prereqs on the HOST (dllm env / mobile-gym repo), started separately:
#   1. simulator:  npm run dev   (in the mobile-gym repo)      # http://127.0.0.1:3000
#   2. env pool:   python mobileagent/mobilegym/mobilegym_env_pool_server.py --port 18080
#                  (needs bench_env from the mobile-gym repo on PYTHONPATH)
#
# Why this exact config (full story: memory/qwen35-official-bridge-fix.md):
#   Qwen3.5 is a hybrid gated-delta-net (GDN) model. Training it without garbage
#   output required: the OFFICIAL megatron.bridge (not slime's custom one),
#   colocate + train.py (so weight sync uses the official export path), bshd
#   (GDN can't do packed/thd seqs), --no-rope-fusion, and a patched torch_memory_saver.
# ============================================================
SIF=/weka/scratch/aszalay1_ssci/yy/sif/slime_latest.sif
apptainer exec --nv --bind /weka/scratch "$SIF" bash -c '
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  # Use the container-installed megatron.core / megatron.bridge (matched pair).
  export OFFICIAL_MBRIDGE_ROOT=
  export MEGATRON_LM_PATH=/root/Megatron-LM
  export HF_CKPT=/weka/scratch/aszalay1_ssci/yy/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  export MODEL_ARGS_FILE=/weka/scratch/aszalay1_ssci/yy/mobileagent/slime/scripts/models/qwen3.5-4B-VL.sh
  export GUI_AGENT_CLASS_PATH=agents.qwen35_agent.Qwen35VLAgentLocal
  export GUI_ENV_SERVER_URL=http://127.0.0.1:18080
  export MGYM_META_PATH=/weka/scratch/aszalay1_ssci/yy/mobileagent/mobilegym/mobilegym_meta/easy.json

  # --- Qwen3.5 GDN training requirements ---
  export SLIME_QWEN35_OFFICIAL_BRIDGE=1   # route HF<->Megatron through official AutoBridge
  export COLOCATE=1                       # so weight sync uses HfWeightIteratorBridge (official export)
  export TRAIN_ENTRY=train.py             # colocate is sync-only (train_async.py forbids it)
  export TMS_PATH=/weka/scratch/aszalay1_ssci/yy/tms_build   # torch_memory_saver .so (container ships none)

  # --- capacity / memory (colocate shares GPUs; long multimodal seqs are heavy) ---
  export NUM_GPUS=4 ACTOR_GPUS=4 ROLLOUT_GPUS=4   # TP=4 across all 4 GPUs
  export ROLLOUT_BATCH_SIZE=8 N_SAMPLES_PER_PROMPT=8
  export GUI_TRAJECTORY_CONCURRENCY=24
  export SGLANG_MEM_FRACTION=0.6

  # --- logging --- (set WANDB_KEY in your shell env; leave empty to disable wandb)
  export WANDB_KEY=${WANDB_KEY:-}
  export WANDB_PROJECT=mobilegym_rl WANDB_GROUP=qwen35-4b

  cd /weka/scratch/aszalay1_ssci/yy/mobileagent/slime
  bash ../mobilegym/gui_mobilegym_rl.sh
'
