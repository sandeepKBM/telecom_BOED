#!/usr/bin/env python3
"""[telecom_boed] S4 D3: writes configs/runs/s4_*.yaml (refuses to overwrite: run configs are immutable once used).

s4_dagger_student_train54  boed-guess-dagger on the SFT LoRA (`sft`), train54, 1 trial
s4_dagger_student_pool200  same, 200 pool tasks = random.Random(20261116).sample(pool of configs/splits/sft_v1.json, 200) (pool is train-safe, no dev fault sets)
s4_sft2_guess_dev20        copy of s3_sft_guess_dev20 with the LoRA served as `sft2` (S4 eval)
Run: TAU2_DATA_DIR=... python scripts/s4_write_configs.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from telecom_boed.learn import splits as S
from telecom_boed.tau2_ext import register

SEED = 20261116
HDR = "# [telecom_boed] run config (immutable once used: add a new named config, never edit). S4, 2026-11-16. {why}\n"
STUDENT = ("name: {name}\nstatus: ready\nagent: boed-guess-dagger\nagent_kwargs: {{scorer: reach, time_budget_ms: 2000}}\nuser: user_simulator\n"
           "domain: telecom\nsplit: full\ntask_ids: {ids}\nnum_trials: 1\nseed: 400\nmax_steps: 100\nmax_concurrency: 6\nmax_errors: 10\n"
           "llm:\n  model: hosted_vllm/sft\n  temperature: 0.0\n  extra_body: {{chat_template_kwargs: {{enable_thinking: false}}}}\n"
           "user_llm:\n  model: hosted_vllm/Qwen/Qwen3-8B\n  temperature: 0.0\n  extra_body: {{chat_template_kwargs: {{enable_thinking: false}}}}\n"
           "boed_config: configs/boed_v2_tmpl_rollout.yaml\neval_final: false\n")


def main() -> int:
    sp = S.load_splits()
    pool = sp["pool"]
    pool200 = random.Random(SEED).sample(pool, 200)
    dev_faults = {S.parse_task_id(t)[1] for t in sp["dev20"]}
    assert register.train_safe(pool200) and not {S._faults(t) for t in pool200} & dev_faults and not set(pool200) & set(sp["dev20"])
    why = "student rollout with shadow-teacher labels (tau2_ext/dagger_agent.py); LoRA sft_v1/epoch2 served as `sft`; user stays base Qwen3-8B. {n}."
    out = {
        "s4_dagger_student_train54": HDR.format(why=why.format(n="train54, 1 trial")) + STUDENT.format(name="s4_dagger_student_train54", ids=json.dumps(sp["train54"])),
        "s4_dagger_student_pool200": HDR.format(why=why.format(n=f"200 pool tasks (seed {SEED}), 1 trial")) + STUDENT.format(
            name="s4_dagger_student_pool200", ids=json.dumps(pool200)),
    }
    s3 = (S.RUNS_DIR / "s3_sft_guess_dev20.yaml").read_text().splitlines(keepends=True)
    body = "".join(s3[1:]).replace("name: s3_sft_guess_dev20", "name: s4_sft2_guess_dev20").replace("model: hosted_vllm/sft\n", "model: hosted_vllm/sft2\n", 1)
    out["s4_sft2_guess_dev20"] = HDR.format(why="copy of s3_sft_guess_dev20 with the sft_v2 LoRA served as `sft2` (S4 eval, dev20, 2 trials).") + body
    for name, text in out.items():
        p = S.RUNS_DIR / f"{name}.yaml"
        if p.exists():
            print(f"{p} exists; not overwritten", file=sys.stderr)
            return 1
    for name, text in out.items():
        (S.RUNS_DIR / f"{name}.yaml").write_text(text)
        print("wrote", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
