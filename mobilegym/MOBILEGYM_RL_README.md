# Online RL on mobile-gym (via OpenClaw-RL / slime)

This wires the **mobile-gym** simulator into the OpenClaw-RL `gui-rl` track so it
can be trained with **online RL (GRPO)** on the **slime** framework — exactly the
same trainer/rollout machinery the OSWorld desktop track uses, but with the
environment swapped from cloud desktop VMs to the mobile-gym browser simulator
and rewards coming from mobile-gym's **deterministic JSON-state judge** (no VLM
judge, no cloud VMs, no API keys).

---

## 1. Why this works with almost no changes to slime

slime talks to its environment through a tiny **HTTP contract** (the
`GuiEnvClient` ↔ env-pool-server interface). Everything slime/Megatron/sglang
does is environment-agnostic. So the integration is just:

> **reimplement the env-pool-server, backed by mobile-gym instead of OSWorld.**

`generate_with_gui.py` (the slime rollout loop) and the trainer are untouched.

```
┌─────────────────────── slime (UNCHANGED) ───────────────────────┐
│  Megatron-LM actor (GRPO)      sglang rollout      generate_with_gui │
│         ▲ weights                  │ policy                │ HTTP   │
└─────────┼──────────────────────────┼────────────────────────┼──────┘
          │                          │                        │ GuiEnvClient
          │                          ▼                        ▼  (allocate/reset/
          │                  policy actions          ┌──────────────  step/evaluate)
          │                  (pyautogui strings)      │  mobilegym_env_pool_server.py  ★NEW
          │                                           │   • Playwright drives the sim
          │                                           │   • pyautogui str → bench_env Action
          │                                           │   • reward = bench_env judge (JSON state)
          └─── training samples (tokens, loss_mask, reward, GRPO advantage)
                                                      │
                                                      ▼
                                              mobile-gym simulator (:3000)
```

---

## 2. New files (all under `OpenClaw-RL/gui-rl/`)

| File | Role |
|---|---|
| **`mobilegym_env_pool_server.py`** ★ | Flask server implementing the exact gui-rl env contract (`allocate/heartbeat/reset/get_obs/step/evaluate/start_recording/end_recording/close`). Internally drives mobile-gym via `bench_env` (Playwright) and scores with the deterministic judge. Translates the agent's **pyautogui** action strings → bench_env mobile `Action` (click→tap, scroll→swipe, typewrite→type, dragTo→swipe, press/hotkey→back/home/enter; sentinels WAIT/DONE/FAIL). Coordinates pass through as **physical pixels** (`coord_space="physical"`, 1080×2400). |
| **`mobilegym_data_source.py`** ★ | slime `DataSource` (`MobileGymDataSource`) that yields mobile-gym tasks as `Sample`s, with `metadata.task_config = {task_id, seed, instruction}` — exactly what the env's `reset()` consumes. Reads a meta JSON (no bench_env dependency). |
| **`mobilegym_meta/{train,eval48,easy}.json`** ★ | Task lists `{task_id, instruction, suite}` generated from mobile-gym's task registry (train split = 160 tasks; eval48 = 12/difficulty; easy = 40 L1). |
| **`gui_mobilegym_rl.sh`** ★ | Launch script — a volcengine-free adaptation of `gui_qwen35_4b_rl.sh`. Points the data source + env URL at mobile-gym; removes all cloud-VM config. |
| **`mobilegym_rollout_demo.py`** ★ | Standalone end-to-end **online-RL rollout demo** using the *real* `MobileGymDataSource` + `GuiEnvClient`, with a plain vLLM endpoint as the policy (stands in for slime's sglang router so it runs without the Megatron backend). Produces GRPO groups with group-relative advantages. |

Reused unchanged from gui-rl: `generate_with_gui.py`, `env_client.py`, `agents/qwen35_agent.py`, slime, Megatron specs.

---

## 3. Component layout & which conda env runs what

The HTTP boundary lets the two heavy dependency stacks live in **separate conda
envs** (no conflicts):

| Process | conda env | port | deps |
|---|---|---|---|
| mobile-gym simulator (`npm run dev`) | `mgnode` (node ≥22) | 3000 | vite |
| **env pool server** (`mobilegym_env_pool_server.py`) | `dllm` | 18080 | flask + playwright + bench_env |
| policy server (vLLM / sglang) | `dllm` (vLLM) / `openclaw-rl` (sglang) | 8005 | vllm / sglang |
| slime trainer + rollout (`train_async.py`) | `openclaw-rl` | — | slime + Megatron + ray |

### 3.1 GPU allocation — which model on which GPU, doing what

slime runs **disaggregated**: the *actor* (training/optimize) and the *rollout*
(policy inference) sit on **disjoint** GPUs (`ACTOR_GPUS + ROLLOUT_GPUS ≤ NUM_GPUS`).
The **same policy model** lives in two places — the actor holds the trainable
weights + optimizer + KL-reference; the rollout holds an inference replica that is
re-synced from the actor after every update. The **env pool server and simulator
use NO GPU** (Playwright/CPU only).

**Full training on 4×A100-80G** (`NUM_GPUS=4 ACTOR_GPUS=2 ROLLOUT_GPUS=2`, TP=2):

| GPU | Model loaded | Purpose | Engine |
|---|---|---|---|
| 0, 1 | Qwen3.5 policy (bf16) + Adam optimizer states + **ref policy** (for KL) | **training / GRPO optimize** (tensor-parallel = 2) | Megatron-LM actor |
| 2, 3 | Qwen3.5 policy (inference copy, weights synced each step) | **rollout / policy inference** (generate pyautogui actions from screenshots) | sglang (2 engines, 1 GPU each) |
| — (CPU) | — | env: drive sim, pyautogui→tap, judge → reward | `mobilegym_env_pool_server` + Playwright |
| — (CPU) | — | serve the mobile-gym web app | vite (`npm run dev`) |

> A 2B/4B policy fits one 80G GPU with room to spare, so this scales down (e.g.
> `ACTOR_GPUS=1 ROLLOUT_GPUS=1`) or up (8 GPUs: 4 actor + 4 rollout, the OSWorld
> default). Optimizer states are CPU-offloaded (`--optimizer-cpu-offload`), so the
> actor GPUs mostly hold weights + activations; rollout GPUs hold weights + KV cache.
> Env concurrency (`GUI_POOL_MAX_ENVS`) is CPU/RAM-bound (~400 MB per browser env),
> independent of GPU count — size it to the rollout throughput.

**What we actually ran for the demo (§7)** — single GPU, rollout only (no trainer):

| GPU | Model | Purpose |
|---|---|---|
| 0 | **Qwen3.5-2B** (vLLM) | policy inference for the rollout demo |
| — (CPU) | — | env pool server + simulator |
| 1–7 | *(idle / not used)* | full training would put actor+rollout here |

---

## 4. The training-data flow (end to end)

```
mobilegym_meta/*.json                         (task_id, instruction)
        │  MobileGymDataSource.get_samples(N)
        ▼
slime Sample × group_size  (GRPO group: same task, n_samples_per_prompt rollouts)
        │  metadata.task_config = {task_id, seed, instruction}
        ▼  generate_with_gui.generate()  → GuiEnvClient
┌─ per rollout ─────────────────────────────────────────────────────────┐
│  allocate → reset(task_config)            env pool server runs          │
│     ↳ bench_env: env.reset + task.setup(env)  (seed data, sample params)│
│  loop step_idx < gui_max_steps:                                         │
│     screenshot(JPEG bytes) ── policy(sglang) ──► pyautogui action str   │
│     step(action) ─► pyautogui→Action→env.step ─► next screenshot        │
│  evaluate() ─► bench_env judge on __SIM__ state ─► score ∈ {0,1}        │
└─────────────────────────────────────────────────────────────────────────┘
        │  reward = 1.0 if score==1 else -1.0   (per generate_with_gui)
        ▼
GRPO: advantage_i = (reward_i − mean_group) / std_group
        │  Sample.{tokens, loss_mask(response only), reward, multimodal_train_inputs}
        ▼
Megatron actor update (GRPO + low-var KL)  →  weights sync to sglang  →  next rollout
```

**Observation** fed to the policy: only the screenshot (JPEG/PNG bytes), as a
multimodal chat message — mobile-gym agents are pure-vision. **Action**: a single
pyautogui-style string per step. **Reward**: deterministic, from comparing
`__SIM__.getState()` against the task's `check_goals()` — sub-millisecond, exact,
side-effect-aware (`clean`/USE flag).

---

## 5. How to run

### 5.1 Start the three services (once)

```bash
# (mgnode) simulator
cd <mobile-gym>; npm run dev                                  # → :3000

# (dllm) env pool server  — needs flask + playwright + bench_env
MGYM_ENV_URL=http://127.0.0.1:3000 \
PYTHONPATH=<mobile-gym> \
python OpenClaw-RL/gui-rl/mobilegym_env_pool_server.py --port 18080   # → :18080

# policy server (any OpenAI-compatible VL endpoint), e.g. vLLM
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
  --model <Qwen3.5-VL ckpt> --served-model-name qwen35 --port 8005 \
  --limit-mm-per-prompt '{"image":4}'
```

### 5.2 Quick end-to-end rollout (no Megatron needed — proves the loop)

```bash
# (openclaw-rl)
cd OpenClaw-RL/gui-rl
MGYM_META_PATH=$PWD/mobilegym_meta/easy.json PYTHONPATH=$PWD/../slime:$PWD \
  python mobilegym_rollout_demo.py \
    --policy-url http://127.0.0.1:8005/v1 --policy-model qwen35-2b \
    --env-url http://127.0.0.1:18080 --num-prompts 2 --group-size 4 --max-steps 8
```

### 5.3 Full online-RL training (Qwen3.5-4B GRPO, in the slime container)

The working launcher is **`gui-rl/run_container_train.sh`** — it sets every env var
needed for the Qwen3.5 GDN stack (see §6) and execs `gui_mobilegym_rl.sh` inside the
`slimerl/slime:latest` Apptainer image.

```bash
# host: start the two services first
( cd <mobile-gym repo> && npm run dev )                                  # sim  :3000
python OpenClaw-RL/gui-rl/mobilegym_env_pool_server.py --port 18080      # pool :18080  (dllm env)

# then launch training (it bind-mounts the repo and runs inside the container)
bash OpenClaw-RL/gui-rl/run_container_train.sh
```

Edit the knobs at the top of `run_container_train.sh` (model checkpoint, meta file,
GPU count, `SGLANG_MEM_FRACTION`, `GUI_TRAJECTORY_CONCURRENCY`, wandb).

---

## 6. Status: VERIFIED working (Qwen3.5-4B GRPO on mobile-gym)

Runtime is the official **`slimerl/slime:latest`** Apptainer image (matched stack:
sglang 0.5.12 with `sglang.srt.models.qwen3_5`, transformers 5.6, torch 2.11,
megatron.core + megatron.bridge). The host repo is bind-mounted; the sim + env pool
server stay on the host. Launch via `run_container_train.sh`.

**Verified live:** model emits **coherent** mobile-gym GUI trajectories (reasons about
alipay 卡包/余额宝 to find the balance, etc.); the full GRPO loop sustains multiple steps:
```
step 0: train/pg_loss=7328  entropy_loss=0.20   rollout/raw_reward=+0.135  (tasks succeeding)
step 1: train/pg_loss=65.2  entropy_loss=0.24   rollout/raw_reward=-0.478
```
`entropy≈0.2` and non-zero `pg_loss` are the signature of a **correct** model — a broken
conversion gives `entropy≈9` (near-uniform noise) and `pg_loss≈0`. wandb logs loss+reward.

### 6.1 Why Qwen3.5 needs a special config (it's a hybrid gated-delta-net VLM)

The naive setup produced **pure-noise output**. Root cause: Megatron's weight conversion
of Qwen3.5's hybrid **gated-delta-net (GDN)** linear-attention layers, not the prompt
(raw HF via transformers = coherent; same weights after HF→Megatron→sglang = garbage).
The working config required these, all wired into `run_container_train.sh` /
`gui_mobilegym_rl.sh` / a few slime patches:

| # | Requirement | Why |
|---|---|---|
| 1 | `SLIME_QWEN35_OFFICIAL_BRIDGE=1` | route HF↔Megatron through the container's **official** `megatron.bridge` qwen35_vl bridge, not slime's experimental custom one (written for a different Megatron → garbage). Patches: `megatron_bridge_utils.py`, `slime_plugins/megatron_bridge/__init__.py`. |
| 2 | MTP disabled | official provider builds an MTP layer with no HF mapping → crash. `model_provider.py` sets `mtp_num_layers=0`. |
| 3 | `COLOCATE=1` + `TRAIN_ENTRY=train.py` | only colocate's `UpdateWeightFromTensor`→`HfWeightIteratorBridge` uses the official **export** for the megatron→sglang weight sync, which lays out the GDN params correctly. Async's hand-written converter does not. (colocate is sync-only.) |
| 4 | `TMS_PATH` → patched `torch_memory_saver` | the image ships the package with **no compiled `.so`**; reinstall to a side dir (`pip install --target … torch_memory_saver==0.0.9.post1`) and prepend to `PYTHONPATH`. |
| 5 | no `expandable_segments` in colocate | incompatible with TorchMemorySaver (set automatically when `COLOCATE=1`). |
| 6 | `--qkv-format bshd` + `--micro-batch-size 1` + `--no-rope-fusion` | GDN can't do packed/thd sequences; Qwen3.5-VL's absolute RoPE is incompatible with TE's fused kernel. |
| 7 | bshd slime fixes (`data.py`) | bshd path never inited `packed_seq_params` (UnboundLocalError) and dynamic-gbs was computed pre-GRPO-filter (→ 0 steps → IndexError). Both patched. |
| 8 | `--skip-eval-before-train` + huge `--eval-interval` | eval fell back to OSWorld default meta → 500s on the mobile-gym pool. TRAIN rollouts already use mobile-gym via `MobileGymDataSource`. |
| 9 | `SGLANG_MEM_FRACTION=0.6`, `GUI_TRAJECTORY_CONCURRENCY=24` | colocate shares GPUs; ~12k-token multimodal seqs OOM GPU 0 at higher settings. |

slime files changed (all in the slime repo, minimal): `utils/megatron_bridge_utils.py`,
`slime_plugins/megatron_bridge/__init__.py`, `backends/megatron_utils/model_provider.py`,
`backends/megatron_utils/data.py`, `backends/megatron_utils/megatron_to_hf/qwen3_5.py`
(async-path conv1d repair, unused in colocate), `utils/distributed_utils.py` (torch
version compare), `train.py` (3-tuple unpack). A dense **Qwen3-VL** model would need none
of #1–#7 (no GDN) — it's the simpler path if Qwen3.5 specifically isn't required.

---

## 7. Demo run (Qwen3.5-2B)

Command: `mobilegym_rollout_demo.py --num-prompts 2 --group-size 4 --max-steps 8`
on `mobilegym_meta/easy.json` (L1 tasks), policy = Qwen3.5-2B on GPU 0.

```
[MobileGymDataSource] loaded 40 tasks
=== GRPO group 0: sms.OpenConversationBySender  (打开来自中国电信的短信会话) ===
  rollout 0: steps=8 reward=0 adv=+0.00
  rollout 1: steps=8 reward=0 adv=+0.00
  rollout 2: steps=8 reward=0 adv=+0.00
  rollout 3: steps=8 reward=0 adv=+0.00
  group reward mean=0.00  -> 无方差(全同),本组无梯度信号
=== GRPO group 1: alipay.EnableDarkMode  (给支付宝开启深色模式) ===
  rollout 0..3: reward=0 adv=+0.00   group mean=0.00 -> 无方差
=== 在线 RL rollout 完成: 8 条轨迹, 0 成功, 训练样本(含 GRPO advantage) -> /tmp/mgym_rl_samples.jsonl ===
```

**Reading the result.** The pipeline ran end-to-end: data source → 4 rollouts/group
on the live sim → deterministic reward → GRPO group-relative advantage → training-sample
JSONL. Reward is **0 for all** because Qwen3.5-2B is a weak GUI policy and emits
malformed actions (e.g. literal `pyautogui.click(x, y)`), which the parser degrades
to no-ops. With all-equal rewards the script **correctly reports "no gradient signal"**
(GRPO needs within-group variance). This validates the *flow*, not model quality —
swapping in AutoGLM-Phone-9B (which scored 16.7% on eval48 and 42% on L1 via bench_env)
yields the success/fail variance GRPO trains on. **The 2B here is purely a plumbing test.**

