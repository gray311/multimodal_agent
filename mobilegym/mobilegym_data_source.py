"""
mobilegym_data_source.py — slime DataSource that feeds **mobile-gym** tasks into
the gui-rl rollout, replacing the OSWorld GuiMetaDataSource.

It reads a pre-generated mobile-gym meta JSON (a flat list of
{task_id, instruction, suite}) so this module has NO dependency on bench_env /
playwright — generate the meta once with tools/gen_mobilegym_meta.py (in the
mobile-gym repo / dllm env), then point MGYM_META_PATH here.

Each prompt Sample carries metadata.task_config = {task_id, seed, instruction},
which is exactly what mobilegym_env_pool_server.reset() consumes.

Env vars:
  MGYM_META_PATH   path to the meta JSON (required)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from slime.utils.types import Sample

from gui_data_source import GuiMetaDataSource


class MobileGymDataSource(GuiMetaDataSource):
    def __init__(self, args):
        # init base state without running GuiMetaDataSource.__init__ (which loads OSWorld)
        self.args = args
        self.buffer = []
        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0

        meta_path = Path(os.getenv("MGYM_META_PATH", str(Path(__file__).resolve().parent / "mobilegym_meta" / "train.json")))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, dict):  # allow {suite: [ids...]} or {suite: [{task_id,instruction}]}
            flat = []
            for suite, items in meta.items():
                for it in items:
                    if isinstance(it, str):
                        flat.append({"task_id": it, "instruction": "", "suite": suite})
                    else:
                        flat.append({**it, "suite": it.get("suite", suite)})
            meta = flat

        tasks = []
        for i, it in enumerate(meta):
            task_id = it["task_id"]
            instruction = it.get("instruction", "")
            suite = it.get("suite", task_id.split(".", 1)[0])
            tasks.append({
                "domain": suite,
                "example_id": task_id,
                "instruction": instruction,
                # consumed verbatim by mobilegym_env_pool_server.reset()
                "task_config": {"task_id": task_id, "seed": i, "instruction": instruction},
            })
        if not tasks:
            raise RuntimeError(f"No mobilegym tasks loaded from {meta_path}")
        self.tasks = tasks
        print(f"[MobileGymDataSource] loaded {len(tasks)} tasks from {meta_path}")
