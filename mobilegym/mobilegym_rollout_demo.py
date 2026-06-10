"""
mobilegym_rollout_demo.py — end-to-end online-RL rollout on mobile-gym, using the
REAL integration code (MobileGymDataSource + GuiEnvClient + the env pool server +
the deterministic judge). The only thing standing in for slime's Megatron/sglang
trainer is the policy call: we hit a plain vLLM OpenAI endpoint instead of slime's
sglang router (which would require the Megatron training backend).

It demonstrates the full online-RL DATA flow:
    task (data source) -> GRPO group of N rollouts
        each rollout: reset -> [screenshot -> policy -> pyautogui action -> step]* -> evaluate
    -> deterministic reward -> group-relative GRPO advantage -> training sample

Run (openclaw-rl env):
  MGYM_META_PATH=mobilegym_meta/eval48.json \
  PYTHONPATH=../slime:. python mobilegym_rollout_demo.py \
    --policy-url http://127.0.0.1:8005/v1 --policy-model qwen35-2b \
    --env-url http://127.0.0.1:18080 --num-prompts 2 --group-size 4 --max-steps 8
"""
from __future__ import annotations

import argparse, asyncio, base64, json, re, statistics, time, types
import httpx

import slime.utils.http_utils as hu
hu._http_client = httpx.AsyncClient(timeout=httpx.Timeout(None))

from env_client import GuiEnvClient
from mobilegym_data_source import MobileGymDataSource

SYS = (
    "你是手机 GUI agent。根据截图和任务,每步只输出一个动作,格式严格为一行:\n"
    "ACTION: pyautogui.click(x, y)   # 点击,坐标是 1080x2400 屏幕的像素\n"
    "ACTION: pyautogui.scroll(-100)  # 向下滚动(正数向上)\n"
    'ACTION: pyautogui.typewrite("文本")  # 输入文本\n'
    "ACTION: DONE   # 任务完成时\n"
    "先简要思考,最后另起一行输出 ACTION:。"
)
_RE_ACT = re.compile(r"ACTION:\s*(.+)", re.I)


async def policy_action(client: httpx.AsyncClient, url, model, instruction, screenshot: bytes, history: list[str]) -> str:
    b64 = base64.b64encode(screenshot).decode()
    hist = ("\n已执行: " + " | ".join(history[-4:])) if history else ""
    msgs = [
        {"role": "system", "content": SYS},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": f"任务: {instruction}{hist}\n输出下一个 ACTION:"},
        ]},
    ]
    r = await client.post(f"{url}/chat/completions",
                          json={"model": model, "messages": msgs, "temperature": 1.0, "max_tokens": 256})
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"]
    m = _RE_ACT.search(txt)
    return (m.group(1).strip() if m else "DONE")


async def rollout_one(envc: GuiEnvClient, pol: httpx.AsyncClient, args, sample, idx: int) -> dict:
    tc = sample.metadata["task_config"]; instr = sample.metadata["instruction"]
    lease = await envc.allocate(f"{tc['task_id']}:{idx}:{int(time.time()*1000)%100000}")
    lid = lease["lease_id"]; steps = []
    try:
        obs = await envc.reset(lid, tc)
        for st in range(args.max_steps):
            act = await policy_action(pol, args.policy_url, args.policy_model, instr, obs["screenshot"], steps)
            steps.append(act)
            obs, _, done, _ = await envc.step(lid, act, 0.4)
            if done or act.strip() == "DONE":
                break
        await envc.step(lid, "DONE", 0.0)
        score = await envc.evaluate(lid)
    finally:
        await envc.close(lid)
    return {"task_id": tc["task_id"], "rollout": idx, "n_steps": len(steps),
            "actions": steps, "reward": float(score)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-url", default="http://127.0.0.1:8005/v1")
    ap.add_argument("--policy-model", default="qwen35-2b")
    ap.add_argument("--env-url", default="http://127.0.0.1:18080")
    ap.add_argument("--num-prompts", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--out", default="/tmp/mgym_rl_samples.jsonl")
    args = ap.parse_args()

    ds = MobileGymDataSource(types.SimpleNamespace(n_samples_per_prompt=args.group_size, save="/tmp/mgym_ds"))
    groups = ds.get_samples(args.num_prompts)   # [[s]*group_size] * num_prompts
    envc = GuiEnvClient(args.env_url)
    pol = httpx.AsyncClient(timeout=httpx.Timeout(None))

    all_samples = []
    for gi, group in enumerate(groups):
        instr = group[0].metadata["instruction"]; tid = group[0].metadata["task_config"]["task_id"]
        print(f"\n=== GRPO group {gi}: {tid} ===\n  指令: {instr[:60]}")
        # concurrent rollouts in the group
        results = await asyncio.gather(*[rollout_one(envc, pol, args, group[i], i) for i in range(len(group))])
        rewards = [r["reward"] for r in results]
        mean = statistics.mean(rewards); std = statistics.pstdev(rewards) or 1.0
        for r in results:
            adv = (r["reward"] - mean) / std          # GRPO group-relative advantage
            r["advantage"] = round(adv, 3); r["group"] = gi
            all_samples.append(r)
            print(f"  rollout {r['rollout']}: steps={r['n_steps']:2d} reward={r['reward']:.0f} adv={r['advantage']:+.2f}  acts={r['actions'][:3]}")
        print(f"  group reward mean={mean:.2f}  -> {'有方差,可训' if std and len(set(rewards))>1 else '无方差(全同),本组无梯度信号'}")

    with open(args.out, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    nz = sum(1 for s in all_samples if s["reward"] > 0)
    print(f"\n=== 在线 RL rollout 完成: {len(all_samples)} 条轨迹, {nz} 条成功, 训练样本(含 GRPO advantage) -> {args.out} ===")


if __name__ == "__main__":
    asyncio.run(main())
