"""
mobilegym_env_pool_server.py — a drop-in replacement for env_pool_server.py that
backs the OpenClaw-RL gui-rl rollout contract with the **mobile-gym** simulator
instead of OSWorld desktop VMs.

It exposes the exact HTTP contract GuiEnvClient expects
(allocate / heartbeat / reset / get_obs / step / evaluate / start_recording /
end_recording / close / status / healthz), but internally drives mobile-gym via
bench_env (Playwright + the deterministic JSON-state judge).

Design notes
------------
* Runs in the `dllm` conda env (which has playwright + bench_env). slime runs in
  the `openclaw-rl` env and talks to this server over HTTP — no shared deps.
* The agent's parsed `action` arrives as a single string. We accept the desktop
  pyautogui vocabulary (click/scroll/typewrite/dragTo/press/hotkey) plus the
  sentinels WAIT/DONE/FAIL, and translate each to a bench_env Action. Coordinates
  are passed through as physical pixels (coord_space="physical"), so the model's
  pixel coords map 1:1 onto the 1080x2400 mobile screenshot.
* reward is delivered only via /evaluate, computed by the mobile-gym task judge
  (success -> 1.0 else 0.0), matching the harness's `eval_score == 1` binarization.

Env vars
--------
  MGYM_ENV_URL         simulator URL (e.g. http://127.0.0.1:3000)   [required]
  MGYM_HEADLESS        "1" (default) headless chromium
  MGYM_COORD_SPACE     "physical" (default) | "norm_0_1000" | "norm_0_1"
  MGYM_HOST / MGYM_PORT  bind address (default 127.0.0.1:18080)
  MGYM_STEP_DELAY      delay_after_action seconds (default 0.5)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from flask import Flask, jsonify, request

# bench_env lives in the mobile-gym repo; ensure it's importable (PYTHONPATH or cwd).
from bench_env.env import MobileGymEnv
from bench_env.env.base import Action, ActionType, Observation
from bench_env.task import load_tasks
from bench_env.task.judge import JudgeInput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mgym.env_pool_server")
app = Flask(__name__)

ENV_URL = os.environ.get("MGYM_ENV_URL", "http://127.0.0.1:3000")
HEADLESS = os.environ.get("MGYM_HEADLESS", "1") == "1"
COORD_SPACE = os.environ.get("MGYM_COORD_SPACE", "physical")
STEP_DELAY = float(os.environ.get("MGYM_STEP_DELAY", "0.5"))
PHYS_W, PHYS_H = 1080, 2400


# --------------------------------------------------------------------------- #
# background asyncio loop (bench_env is async; Flask handlers are sync)
# --------------------------------------------------------------------------- #
_loop = asyncio.new_event_loop()
def _loop_runner():
    asyncio.set_event_loop(_loop)
    _loop.run_forever()
threading.Thread(target=_loop_runner, daemon=True).start()

def run_coro(coro, timeout: float = 180.0):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


# --------------------------------------------------------------------------- #
# pyautogui-string  ->  bench_env Action
# --------------------------------------------------------------------------- #
_NUM = r"\s*([-\d.]+)\s*"
_RE_CLICK = re.compile(rf"pyautogui\.click\({_NUM},{_NUM}")
_RE_DCLICK = re.compile(rf"pyautogui\.doubleClick\({_NUM},{_NUM}")
_RE_RCLICK = re.compile(rf"pyautogui\.rightClick\({_NUM},{_NUM}")
_RE_MOVE = re.compile(rf"pyautogui\.moveTo\({_NUM},{_NUM}")
_RE_DRAG = re.compile(rf"pyautogui\.dragTo\({_NUM},{_NUM}")
_RE_SCROLL = re.compile(rf"pyautogui\.(?:v?scroll|hscroll)\({_NUM}\)")
_RE_TYPE = re.compile(r"""pyautogui\.(?:typewrite|write)\(\s*['"](.*?)['"]""", re.S)
_RE_PRESS = re.compile(r"""pyautogui\.(?:press|hotkey)\(\s*(['"].*?['"](?:\s*,\s*['"].*?['"])*)\)""", re.S)

_KEY_MAP = {  # desktop key -> mobile semantic action
    "enter": ActionType.ENTER, "return": ActionType.ENTER,
    "esc": ActionType.BACK, "escape": ActionType.BACK, "backspace": ActionType.BACK,
}


def _last_point(prev_obs_pt: Optional[list]) -> list:
    return prev_obs_pt or [PHYS_W // 2, PHYS_H // 2]


def parse_pyautogui(action_str: str, last_click: Optional[list]) -> tuple[Optional[Action], bool]:
    """Translate one agent action string to a bench_env Action.
    Returns (action_or_None, done). done=True for DONE sentinel."""
    s = (action_str or "").strip()
    if s in ("DONE", "terminate", "answer"):
        return Action.complete(message=""), True
    if s == "WAIT":
        return Action(ActionType.WAIT, {"value": 1}), False
    if s in ("FAIL", "ABORT"):
        return Action(ActionType.ABORT, {"value": "agent failed"}), True

    if (m := _RE_CLICK.search(s)):
        return Action.click([float(m.group(1)), float(m.group(2))]), False
    if (m := _RE_DCLICK.search(s)):
        return Action(ActionType.DOUBLE_TAP, {"point": [float(m.group(1)), float(m.group(2))]}), False
    if (m := _RE_RCLICK.search(s)):
        return Action(ActionType.LONG_PRESS, {"point": [float(m.group(1)), float(m.group(2))]}), False
    if (m := _RE_DRAG.search(s)):
        x2, y2 = float(m.group(1)), float(m.group(2))
        return Action.swipe(_last_point(last_click), [x2, y2]), False
    if (m := _RE_SCROLL.search(s)):
        amt = float(m.group(1))
        cx, cy = PHYS_W // 2, PHYS_H // 2
        # positive scroll = content up = swipe down→up; negative = swipe up→down
        dy = -PHYS_H // 4 if amt > 0 else PHYS_H // 4
        return Action.swipe([cx, cy], [cx, cy + dy]), False
    if (m := _RE_TYPE.search(s)):
        return Action.type_text(m.group(1)), False
    if (m := _RE_MOVE.search(s)):
        return Action.click([float(m.group(1)), float(m.group(2))]), False  # treat move as tap
    if (m := _RE_PRESS.search(s)):
        keys = [k.strip().strip("'\"").lower() for k in m.group(1).split(",")]
        for k in keys:
            if k in _KEY_MAP:
                return Action(_KEY_MAP[k], {}), False
        return Action(ActionType.ENTER, {}), False  # default

    logger.warning("unparsed action string: %r -> NOOP", s[:80])
    return Action(ActionType.NOOP, {}), False


# --------------------------------------------------------------------------- #
# task loading (mobile-gym task registry)
# --------------------------------------------------------------------------- #
def load_task(task_id: str, seed: int):
    """Fresh task instance for `suite.ClassName` (strips any _i suffix)."""
    base = re.sub(r"_i\d+$", "", task_id)
    suite = base.split(".", 1)[0]
    cands = [t for t in load_tasks(suite=suite, sample_n=1, seed=seed)
             if t.id == base or t.id.startswith(base + "_i") or re.sub(r"_i\d+$", "", t.id) == base]
    if not cands:
        raise ValueError(f"task not found: {task_id} (suite={suite})")
    return cands[0]


# --------------------------------------------------------------------------- #
# lease / env management
# --------------------------------------------------------------------------- #
@dataclass
class Lease:
    lease_id: str
    env: MobileGymEnv
    task: Any = None
    init_obs: Optional[Observation] = None
    last_obs: Optional[Observation] = None
    last_click: Optional[list] = None
    instruction: str = ""
    last_used: float = field(default_factory=time.time)


_leases: dict[str, Lease] = {}
_lock = threading.RLock()


async def _make_env() -> MobileGymEnv:
    env = MobileGymEnv(
        url=ENV_URL, headless=HEADLESS, coord_space=COORD_SPACE,
        delay_after_action=STEP_DELAY, verbose=False,
        viewport_size=(360, 800), physical_size=(PHYS_W, PHYS_H), device_scale_factor=3,
    )
    await env.start()
    return env


def _obs_payload(obs: Optional[Observation]) -> dict:
    b = obs.get_screenshot_bytes() if obs else b""
    return {"screenshot_b64": base64.b64encode(b).decode("utf-8") if b else None}


# --------------------------------------------------------------------------- #
# HTTP routes (mirrors env_pool_server contract)
# --------------------------------------------------------------------------- #
@app.route("/healthz")
def healthz():
    return jsonify(ok=True)


@app.route("/status", methods=["GET", "POST"])
def status():
    with _lock:
        return jsonify(ok=True, pool={"total_envs": len(_leases), "leases": list(_leases)})


@app.route("/allocate", methods=["POST"])
def allocate():
    try:
        env = run_coro(_make_env())
        lid = uuid.uuid4().hex
        with _lock:
            _leases[lid] = Lease(lease_id=lid, env=env)
        return jsonify(ok=True, lease_id=lid, env_id=lid, reused=False)
    except Exception as e:
        logger.exception("allocate failed")
        return jsonify(ok=False, error=str(e)), 500


@app.route("/heartbeat", methods=["POST"])
def heartbeat():
    lid = request.json.get("lease_id")
    with _lock:
        if lid in _leases:
            _leases[lid].last_used = time.time()
            return jsonify(ok=True)
    return jsonify(ok=False, error="no lease"), 404


@app.route("/reset", methods=["POST"])
def reset():
    data = request.json or {}
    lid = data.get("lease_id")
    tc = data.get("task_config") or {}
    with _lock:
        lease = _leases.get(lid)
    if lease is None:
        return jsonify(ok=False, error="no lease"), 404
    try:
        task_id = tc.get("task_id") or tc.get("id")
        seed = int(tc.get("seed", 0))
        if not task_id:
            return jsonify(ok=False, error="task_config needs task_id"), 400
        task = load_task(task_id, seed)

        async def _do():
            from bench_env.runner.base import Controller
            init_obs, _ = await Controller.setup(lease.env, task, eval_mode="text")
            return init_obs
        init_obs = run_coro(_do())
        lease.task = task
        lease.init_obs = init_obs
        lease.last_obs = init_obs
        lease.instruction = tc.get("instruction", getattr(task, "instruction", lambda: "")() if callable(getattr(task, "instruction", None)) else "")
        return jsonify(ok=True, observation=_obs_payload(init_obs))
    except Exception as e:
        logger.exception("reset failed")
        return jsonify(ok=False, error=str(e)), 500


@app.route("/get_obs", methods=["POST"])
def get_obs():
    lid = (request.json or {}).get("lease_id")
    with _lock:
        lease = _leases.get(lid)
    if lease is None:
        return jsonify(ok=False, error="no lease"), 404
    try:
        obs = run_coro(lease.env.get_observation())
        lease.last_obs = obs
        return jsonify(ok=True, observation=_obs_payload(obs))
    except Exception as e:
        logger.exception("get_obs failed")
        return jsonify(ok=False, error=str(e)), 500


@app.route("/step", methods=["POST"])
def step():
    data = request.json or {}
    lid = data.get("lease_id")
    action_str = data.get("action")
    with _lock:
        lease = _leases.get(lid)
    if lease is None:
        return jsonify(ok=False, error="no lease"), 404
    try:
        action, done = parse_pyautogui(action_str, lease.last_click)
        if action and action.action_type == ActionType.CLICK:
            lease.last_click = action.data.get("point")

        async def _do():
            if action is not None and action.action_type not in (ActionType.NOOP,):
                await lease.env.step(action)
            return await lease.env.get_observation()
        obs = run_coro(_do())
        lease.last_obs = obs
        return jsonify(ok=True, observation=_obs_payload(obs), reward=0.0, done=done, info={})
    except Exception as e:
        logger.exception("step failed")
        return jsonify(ok=False, error=str(e)), 500


@app.route("/evaluate", methods=["POST"])
def evaluate():
    lid = (request.json or {}).get("lease_id")
    with _lock:
        lease = _leases.get(lid)
    if lease is None:
        return jsonify(ok=False, error="no lease"), 404
    try:
        # refresh final observation (carries state for the judge)
        last_obs = run_coro(lease.env.get_observation())
        ji = JudgeInput(init_obs=lease.init_obs, last_obs=last_obs, answer=None)
        result = lease.task.evaluate(ji)
        success = bool(getattr(result, "success", False) or getattr(result, "passed", False))
        return jsonify(ok=True, score=1.0 if success else 0.0)
    except Exception as e:
        logger.exception("evaluate failed")
        return jsonify(ok=False, error=str(e), score=0.0), 500


@app.route("/start_recording", methods=["POST"])
def start_recording():
    return jsonify(ok=True)


@app.route("/end_recording", methods=["POST"])
def end_recording():
    return jsonify(ok=True)


@app.route("/close", methods=["POST"])
def close():
    lid = (request.json or {}).get("lease_id")
    with _lock:
        lease = _leases.pop(lid, None)
    if lease is None:
        return jsonify(ok=True)
    try:
        run_coro(lease.env.close())
    except Exception:
        logger.warning("close env failed for %s", lid)
    return jsonify(ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.environ.get("MGYM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("MGYM_PORT", "18080")))
    args = p.parse_args()
    logger.info("mobilegym env pool server on %s:%d  (sim=%s, coord=%s)", args.host, args.port, ENV_URL, COORD_SPACE)
    app.run(host=args.host, port=args.port, threaded=True)
