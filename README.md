# mobileagent — Qwen3.5-4B online RL (GRPO) on mobile-gym

Self-contained copy of the code needed to run **online RL training** of a Qwen3.5-4B
VL policy on the **mobile-gym** Android simulator, using the slime framework inside the
`slimerl/slime:latest` container.

```
mobileagent/
├── slime/       # slime framework (THUDM/Gen-Verse OpenClaw-RL) + our Qwen3.5-GDN patches
├── mobilegym/   # the mobile-gym RL integration (env pool server, data source, launchers)
└── README.md    # this file
```

## What lives where

- **`slime/`** — full slime trainer/rollout framework. 8 files patched for Qwen3.5's hybrid
  gated-delta-net (GDN) — see "Patches" below. We run THIS slime (not the container's).
- **`mobilegym/`** — the integration layer:
  - `run_container_train.sh` ★ — the launcher (edit the knobs at top, then run it).
  - `gui_mobilegym_rl.sh` — slime launch args (sourced by the launcher; all paths relative).
  - `mobilegym_env_pool_server.py` ★ — HTTP env-pool server: drives the mobile-gym sim via
    `bench_env` (Playwright) and returns the deterministic judge reward.
  - `mobilegym_data_source.py` ★ — slime `DataSource` yielding mobile-gym tasks.
  - `mobilegym_meta/*.json` — task lists (`easy.json` = 40 L1 tasks; `train.json`; `eval48.json`).
  - reused from gui-rl: `generate_with_gui.py`, `env_client.py`, `agents/`.

## External dependencies (NOT copied here — referenced by absolute path)

- Container image: `/weka/scratch/aszalay1_ssci/yy/sif/slime_latest.sif`
- HF checkpoint:   `/weka/scratch/.../models--Qwen--Qwen3.5-4B/...`
- torch_memory_saver `.so`: `/weka/scratch/aszalay1_ssci/yy/tms_build` (the image ships none)
- mobile-gym repo (simulator + `bench_env` judge): `/weka/scratch/aszalay1_ssci/yy/mobilegym/`

## How to run

```bash
# 1. host: start the simulator (in the mobile-gym repo)
cd /weka/scratch/aszalay1_ssci/yy/mobilegym && npm run dev            # http://127.0.0.1:3000

# 2. host (dllm env): start the env pool server (needs bench_env on PYTHONPATH)
python /weka/scratch/aszalay1_ssci/yy/mobileagent/mobilegym/mobilegym_env_pool_server.py --port 18080

# 3. launch training (runs inside the container, uses only idle GPUs)
bash /weka/scratch/aszalay1_ssci/yy/mobileagent/mobilegym/run_container_train.sh
```

Healthy training logs `train/pg_loss` (non-zero) + `train/entropy_loss≈0.2` and
`rollout/raw_reward` to wandb. Garbage (broken conversion) would show `entropy≈9`, `pg_loss≈0`.

## Training recipe

All knobs live in `mobilegym/gui_mobilegym_rl.sh` (RL args) and `mobilegym/run_container_train.sh`
(capacity). Numbers below are the current `easy.json` setup; "measured" = observed in a live run.

**Model.** Qwen3.5-4B-VL (hybrid gated-delta-net multimodal). 32 layers, hidden 2560, FFN 9216,
16 attn heads / 4 KV groups, kv-channels 256, vocab 248320; ~1.14B params/rank × TP4 ≈ **4.5B total**
(incl. the ViT vision encoder). Parallelism TP=4, PP=1, CP=1.

**Task scenarios.** `easy.json` = **40 tasks across 17 apps** (wechat 7, wechat_reading 4, alipay 4,
bilibili/calendar/reddit/weather 3 each, notes/tencent_meeting/x 2 each, clock/sms/spotify/map/ebay/
redbook/railway12306 1 each). Alternatives: `train.json` (160), `eval48.json` (48). Reward = mobile-gym
**deterministic JSON-state judge** (per-task success/fail, no VLM judge).

**Sampling / rollout.**
| arg | value | meaning |
|---|---|---|
| `--num-rollout` | 1000 | max rollout iterations (training "rounds") |
| `--rollout-batch-size` | 8 | tasks sampled per rollout iteration |
| `--n-samples-per-prompt` | 8 | rollouts per task (GRPO group → group-relative advantage) |
| → episodes/iter | **64** (8×8) | |
| `--rollout-temperature` | 1.0 | exploratory sampling |
| `GUI_TRAJECTORY_CONCURRENCY` | 24 | parallel envs |

**Trajectory (agentic, multi-step).** `--gui-max-steps 20` (≤20 actions/episode); **measured mean 7.8
steps/traj** (max 19 — most tasks end before the cap). `--gui-max-image-history-length 3` (model sees
the last 3 screenshots). `--rollout-max-response-len 1024` per step; **measured trained-response ≈ 39–42
tokens** (the action, after the qwen3 reasoning-parser strips `<think>`). **Measured full sequence length
≈ 10,620 tokens/sample** (incl. ~3 screenshots of image tokens + history). Truncated ratio ≈ 0.68.

**Training samples per rollout.** `--dynamic_history` expands **each agent step into one training sample**.
Measured: 64 episodes × ~7.8 steps → **~1005 samples/iter**; GRPO drops zero-variance groups (all-succeed
or all-fail) → **~200 effective samples**. `--num-steps-per-rollout 2` (split into 2 gradient updates).

**Optimization.** GRPO advantage; KL `low_var_kl` coef **0.01** (toward the HF ref); Adam **lr 1e-6**
(constant), wd 0.1, β=(0.9,0.95); grad-clip 1.0 (megatron default — caps the ~3.3M raw grad_norm);
dynamic global batch (≈ post-filter sample count), micro-batch-size 1; bf16, `--qkv-format bshd`,
recompute full, optimizer CPU-offload, colocate.

**"Epochs".** Online RL, not epoch-based. 40 tasks ÷ batch 8 = 5 rollouts cover all tasks once (≈1 epoch),
so `--num-rollout 1000` ≈ **200 epochs** (each task resampled with an 8-sample group each pass).
`--save-interval 20` checkpoints every 20 rollouts.

**Compute.** 4×80GB GPU, colocate (actor TP4 + sglang share all 4, time-sliced via offload). Each rollout
iteration ≈ 25–30 min (colocate + 20-step multimodal generation is the bottleneck).

## Patches to slime (why Qwen3.5 needs them — it's a hybrid GDN VLM)

Naive setup gave pure-noise output (broken Megatron weight conversion of the GDN linear-
attention layers, NOT a prompt issue). The working config:

1. `SLIME_QWEN35_OFFICIAL_BRIDGE=1` → use the container's OFFICIAL `megatron.bridge`
   qwen35_vl bridge, not slime's custom one. (`utils/megatron_bridge_utils.py`,
   `slime_plugins/megatron_bridge/__init__.py`)
2. MTP disabled (`backends/megatron_utils/model_provider.py`).
3. **COLOCATE + `train.py`** (not `train_async.py`) — only colocate's weight sync uses the
   official `export_hf_weights`, which lays out GDN params correctly.
4. patched `torch_memory_saver` on `TMS_PATH` (image ships no `.so`); no `expandable_segments`.
5. `--qkv-format bshd` + `--micro-batch-size 1` + `--no-rope-fusion` (GDN can't do packed
   seqs; Qwen3.5-VL absolute RoPE ≠ TE fused kernel).
6. bshd fixes in `backends/megatron_utils/data.py` (init `packed_seq_params`; clamp
   `num_local_gbs` so post-GRPO-filter batches don't yield 0 steps).
7. `--skip-eval-before-train` + huge `--eval-interval` (eval otherwise loads OSWorld meta).
8. `SGLANG_MEM_FRACTION=0.6`, `GUI_TRAJECTORY_CONCURRENCY=24` (colocate OOM tuning).

Also: `utils/distributed_utils.py` (torch version compare), `train.py` (3-tuple unpack),
`backends/megatron_utils/megatron_to_hf/qwen3_5.py` (async-path conv1d repair, unused in colocate).

> A dense **Qwen3-VL** model would need none of 1–6 (no GDN) — simpler if Qwen3.5 isn't required.
> Full debugging story: `mobilegym/MOBILEGYM_RL_README.md` §6.
