#!/bin/bash
# ============================================================
# Online RL training on **mobile-gym** (not OSWorld).
#
# Differences vs gui_qwen35_4b_rl.sh:
#   - NO volcengine / cloud-VM requirement (mobilegym is a browser sim)
#   - env pool server = mobilegym_env_pool_server.py (run separately, see below)
#   - data source     = mobilegym_data_source.MobileGymDataSource (reads MGYM_META_PATH)
#   - reward          = mobile-gym deterministic JSON-state judge (via /evaluate)
#
# PREREQUISITES (start these first, in the mobile-gym repo / dllm env):
#   1. simulator:   npm run dev            # http://127.0.0.1:3000
#   2. env pool:    MGYM_ENV_URL=http://127.0.0.1:3000 \
#                   python OpenClaw-RL/gui-rl/mobilegym_env_pool_server.py --port 18080
#   Then set GUI_ENV_SERVER_URL=http://127.0.0.1:18080 (already default below).
#
# TRAINING BACKEND (same as the OSWorld script — still required):
#   OFFICIAL_MBRIDGE_ROOT, MEGATRON_LM_PATH, HF_CKPT  must point at a Qwen3.5
#   Megatron-Bridge checkout + HF checkpoint. The rollout/env side is fully
#   mobilegym; only the trainer backend is unchanged.
# ============================================================
pkill -9 sglang || true; sleep 2; ray stop --force || true; pkill -9 ray || true; sleep 2
set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="$(cd -- "${SCRIPT_DIR}/../slime" &>/dev/null && pwd)"

# Megatron paths: required on a bare conda env; leave OFFICIAL_MBRIDGE_ROOT empty
# inside the slime docker image (megatron.core / megatron.bridge are pip-installed).
OFFICIAL_MBRIDGE_ROOT=${OFFICIAL_MBRIDGE_ROOT:-}
OFFICIAL_MBRIDGE_SRC="${OFFICIAL_MBRIDGE_ROOT:+${OFFICIAL_MBRIDGE_ROOT}/src}"
MEGATRON_LM_PATH=${MEGATRON_LM_PATH:-${OFFICIAL_MBRIDGE_ROOT:+${OFFICIAL_MBRIDGE_ROOT}/3rdparty/Megatron-LM}}
HF_CKPT=${HF_CKPT:?set to your Qwen3.5 VL checkpoint}
MODEL_ARGS_FILE=${MODEL_ARGS_FILE:-"${SLIME_DIR}/scripts/models/qwen3.5-4B-VL.sh"}
MODEL_ARGS_ROTARY_BASE=10000000 source "${MODEL_ARGS_FILE}"

export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1

NUM_GPUS=${NUM_GPUS:-8}
ACTOR_GPUS=${ACTOR_GPUS:-4}
ROLLOUT_GPUS=${ROLLOUT_GPUS:-4}
MULTIMODAL_KEYS=${MULTIMODAL_KEYS:-'{"image":"images"}'}

# ---- mobile-gym env (replaces all VOLCENGINE_* config) ----
export GUI_ENV_SERVER_URL=${GUI_ENV_SERVER_URL:-"http://127.0.0.1:18080"}
export MGYM_META_PATH=${MGYM_META_PATH:-"${SCRIPT_DIR}/mobilegym_meta/train.json"}
export GUI_RESULT_DIR=${GUI_RESULT_DIR:-"${SCRIPT_DIR}/results/mobilegym_rl"}
rm -rf "${GUI_RESULT_DIR}"; mkdir -p "${GUI_RESULT_DIR}" logs

# sanity: env pool server must be up
curl -fsS "${GUI_ENV_SERVER_URL}/healthz" >/dev/null || {
  echo "mobilegym env pool server not reachable at ${GUI_ENV_SERVER_URL} — start it first (see header)"; exit 1; }

CKPT_ARGS=(--hf-checkpoint "${HF_CKPT}" --ref-load "${REF_LOAD:-${HF_CKPT}}"
  --save "${SAVE_CKPT:-${SCRIPT_DIR}/../ckpt/gui-mobilegym-rl}" --save-interval 20)

ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
ROLLOUT_ARGS=(
  --data-source-path mobilegym_data_source.MobileGymDataSource
  --reward-key score --num-rollout 1000
  --rollout-batch-size ${ROLLOUT_BATCH_SIZE} --n-samples-per-prompt ${N_SAMPLES_PER_PROMPT}
  --rollout-max-response-len 1024 --rollout-temperature 1.0
  --gui-max-steps 20 --gui-wait-after-reset 2 --gui-sleep-after-execution 0.5
  --gui-max-image-history-length 3 --gui-max-reward-image-history-length 1 --num-steps-per-rollout 2)

# eval currently falls back to the OSWorld default meta (mobilegym eval data not
# wired), so its /reset calls 500 against the mobilegym pool. Skip eval-before-train
# and push the periodic eval far out so it doesn't pollute training.
EVAL_ARGS=(--eval-temperature 0.0 --gui-eval-max-steps 20 --gui-eval-sleep-after-execution 0.5
  --gui-eval-wait-after-reset 2 --n-samples-per-eval-prompt 1 --eval-interval 100000 --skip-eval-before-train
  --eval-reward-key acc --eval-function-path generate_with_gui.gui_generate_rollout)

OPTIMIZER_ARGS=(--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
  --adam-beta1 0.9 --adam-beta2 0.95 --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer)
# Qwen3.5 GDN (gated_delta_net) does NOT support packed/thd sequences in this
# Megatron build (raises "GDN does not support packed sequence"). Use padded bshd
# format, which requires disabling dynamic batch size and using --micro-batch-size.
PERF_ARGS=(--tensor-model-parallel-size ${ACTOR_GPUS} --sequence-parallel --pipeline-model-parallel-size 1
  --context-parallel-size 1 --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --megatron-to-hf-mode bridge --qkv-format bshd --micro-batch-size ${MICRO_BATCH_SIZE:-1}
  --use-dynamic-global-batch-size --no-rope-fusion)
GRPO_ARGS=(--advantage-estimator grpo --dynamic_history --use-kl-loss --kl-loss-type low_var_kl --kl-loss-coef 0.01)
SGLANG_ARGS=(--rollout-num-gpus-per-engine ${ROLLOUT_NUM_GPUS_PER_ENGINE:-1}
  --sglang-mem-fraction-static ${SGLANG_MEM_FRACTION:-0.6} --sglang-reasoning-parser qwen3)
CUSTOM_ARGS=(--custom-generate-function-path generate_with_gui.generate
  --custom-rm-path generate_with_gui.reward_func)

WANDB_KEY_VALUE=${WANDB_KEY:-${WANDB_API_KEY:-}}
if [[ -n "${WANDB_KEY_VALUE}" ]]; then
  WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT:-mobilegym_rl}"
    --wandb-group "${WANDB_GROUP:-qwen35-rl}" --wandb-key "${WANDB_KEY_VALUE}")
else
  WANDB_ARGS=()
fi

# Colocate actor + rollout on the same GPUs so megatron->sglang weight sync goes
# through HfWeightIteratorBridge (official bridge export) instead of the hand-written
# convert_to_hf, which gets the GDN conv1d layout wrong for the official provider.
if [[ "${COLOCATE:-0}" == "1" ]]; then
  COLOCATE_ARGS=(--colocate)
else
  COLOCATE_ARGS=()
fi

# colocate uses TorchMemorySaver (sglang sleep/wake) which is incompatible with
# expandable_segments; drop it in colocate mode.
if [[ "${COLOCATE:-0}" == "1" ]]; then
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:2048
else
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:2048
fi
ray start --head --node-ip-address 127.0.0.1 --num-gpus "${NUM_GPUS}" --disable-usage-stats --dashboard-port=8265

RUNTIME_ENV_JSON="{\"env_vars\":{
  \"PYTHONPATH\":\"${TMS_PATH:+${TMS_PATH}:}${OFFICIAL_MBRIDGE_SRC}:${MEGATRON_LM_PATH}:${SCRIPT_DIR}:${SLIME_DIR}\",
  \"GUI_ENV_SERVER_URL\":\"${GUI_ENV_SERVER_URL}\", \"MGYM_META_PATH\":\"${MGYM_META_PATH}\",
  \"GUI_RESULT_DIR\":\"${GUI_RESULT_DIR}\", \"HF_CKPT\":\"${HF_CKPT}\",
  \"GUI_AGENT_CLASS_PATH\":\"${GUI_AGENT_CLASS_PATH}\", \"GUI_TRAJECTORY_CONCURRENCY\":\"${GUI_TRAJECTORY_CONCURRENCY:-64}\",
  \"SLIME_QWEN35_OFFICIAL_BRIDGE\":\"${SLIME_QWEN35_OFFICIAL_BRIDGE:-1}\",
  \"WANDB_API_KEY\":\"${WANDB_KEY_VALUE}\",
  \"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\", \"PYTORCH_CUDA_ALLOC_CONF\":\"${PYTORCH_CUDA_ALLOC_CONF}\"}}"

ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 -u ${TRAIN_ENTRY:-train_async.py} \
  --actor-num-nodes 1 --actor-num-gpus-per-node ${ACTOR_GPUS} --rollout-num-gpus ${ROLLOUT_GPUS} \
  --multimodal-keys "${MULTIMODAL_KEYS}" \
  ${MODEL_ARGS[@]} ${CKPT_ARGS[@]} ${ROLLOUT_ARGS[@]} ${EVAL_ARGS[@]} ${PERF_ARGS[@]} \
  ${OPTIMIZER_ARGS[@]} ${GRPO_ARGS[@]} ${SGLANG_ARGS[@]} ${CUSTOM_ARGS[@]} ${WANDB_ARGS[@]} ${COLOCATE_ARGS[@]}
