"""[telecom_boed] S0 C4: dev20 / train54 / pool splits for teacher data + SFT; writes configs/splits/sft_v1.json and the S1/S3 run configs.

dev20   = random.Random(20261116).sample(sorted(train74), 20)         (held out from every SFT/teacher run; the S3 eval set)
train54 = train74 - dev20
pool    = train-safe catalog ids (no test-40 id, no test-40 fault set under ANY intent) minus train74 minus every id whose fault set
          equals a dev20 fault set (any intent); stratified sample, seed 20261116: all service_issue (cap 150), 350 mobile_data, 350 mms.
Test-40 is never touched: nothing here reads a test id except to exclude it.

CLI: python -m telecom_boed.learn.splits --write   (writes configs/splits/sft_v1.json + configs/runs/{s1,s3}_*.yaml; refuses to overwrite)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from telecom_boed import paths
from telecom_boed.testing.leakage_scan import branch_pool_task_ids, parse_task_id

SEED = 20261116
POOL_QUOTA = {"service_issue": 150, "mobile_data_issue": 350, "mms_issue": 350}
SPLIT_FILE = paths.CONFIG_DIR / "splits" / "sft_v1.json"
RUNS_DIR = paths.CONFIG_DIR / "runs"


def _faults(task_id: str) -> frozenset:
    return parse_task_id(task_id)[1]


def intent_of(task_id: str) -> str:
    return parse_task_id(task_id)[0]


def build_splits() -> dict:
    tasks_p, split_p = paths.telecom_catalog_paths()
    catalog = json.loads(tasks_p.read_text())
    split = json.loads(split_p.read_text())
    train74, test40 = list(split["train"]), set(split["test"])
    dev20 = random.Random(SEED).sample(sorted(train74), 20)
    dev_set = set(dev20)
    train54 = [t for t in sorted(train74) if t not in dev_set]
    dev_faults = {_faults(t) for t in dev20}
    t74 = set(train74)
    safe = branch_pool_task_ids(catalog, test40)
    cand = [t for t in safe if t not in t74 and _faults(t) not in dev_faults]
    rng = random.Random(SEED)
    pool: list[str] = []
    for intent, cap in POOL_QUOTA.items():
        ids = sorted(t for t in cand if intent_of(t) == intent)
        pool += ids if len(ids) <= cap else rng.sample(ids, cap)
    return {"seed": SEED, "dev20": sorted(dev20), "train54": train54, "pool": pool,
            "counts": {"train74": len(train74), "dev20": len(dev20), "train54": len(train54), "pool": len(pool),
                       "pool_candidates": len(cand), "pool_by_intent": dict(Counter(intent_of(t) for t in pool)),
                       "pool_candidates_by_intent": dict(Counter(intent_of(t) for t in cand)),
                       "dev20_by_intent": dict(Counter(intent_of(t) for t in dev20)),
                       "train54_by_intent": dict(Counter(intent_of(t) for t in train54))}}


def load_splits(path: Path | str = SPLIT_FILE) -> dict:
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- run configs
_TEACHER_HDR = ("# [telecom_boed] run config (immutable once used: add a new named config, never edit). S0 C4, 2026-11-16. {why}\n")
_LLM = "llm:\n  model: {model}\n  temperature: 0.0\n  extra_body: {{chat_template_kwargs: {{enable_thinking: false}}}}\n"


def _cfg(name: str, why: str, agent: str, agent_kwargs: str, ids: list[str], trials: int, conc: int, model: str, boed_config: str,
         user_model: str | None = None) -> str:
    s = _TEACHER_HDR.format(why=why)
    s += f"name: {name}\nstatus: ready\nagent: {agent}\n"
    if agent_kwargs:
        s += f"agent_kwargs: {agent_kwargs}\n"
    s += ("user: user_simulator\ndomain: telecom\nsplit: full\n"
          f"task_ids: {json.dumps(ids)}\nnum_trials: {trials}\nseed: 300\nmax_steps: 200\nmax_concurrency: {conc}\nmax_errors: 10\n")
    s += _LLM.format(model=model)
    if user_model:
        s += "user_llm:\n  model: " + user_model + "\n  temperature: 0.0\n  extra_body: {chat_template_kwargs: {enable_thinking: false}}\n"
    s += f"boed_config: {boed_config}\neval_final: false\n"
    return s


def run_configs(sp: dict) -> dict[str, str]:
    teacher_kw = "{scorer: reach, time_budget_ms: 2000}"
    tmpl = "configs/boed_v2_tmpl_rollout.yaml"
    q = "hosted_vllm/Qwen/Qwen3-8B"
    t = "boed-script teacher (same as r2t_script_rollout_native_train20)"
    guess_kw = "{scorer: reach, time_budget_ms: 2000}"
    return {
        "s1_teacher_smoke_train5": _cfg("s1_teacher_smoke_train5", f"{t}; smoke: first 5 of train54, 1 trial.", "boed-script",
                                        teacher_kw, sp["train54"][:5], 1, 3, q, tmpl),
        "s1_teacher_train54x4": _cfg("s1_teacher_train54x4", f"{t}; train54, 4 trials.", "boed-script", teacher_kw, sp["train54"], 4, 8, q, tmpl),
        "s1_teacher_pool": _cfg("s1_teacher_pool", f"{t}; stratified train-safe pool, 1 trial.", "boed-script", teacher_kw, sp["pool"], 1, 8, q, tmpl),
        "s3_teacher_dev20": _cfg("s3_teacher_dev20", f"{t}; dev20 eval, 2 trials.", "boed-script", teacher_kw, sp["dev20"], 2, 3, q, tmpl),
        "s3_base_guess_dev20": _cfg("s3_base_guess_dev20", "boed-guess on base Qwen3-8B (agent + user); dev20 eval, 2 trials.", "boed-guess",
                                    guess_kw, sp["dev20"], 2, 3, q, tmpl),
        "s3_sft_guess_dev20": _cfg("s3_sft_guess_dev20", "boed-guess on the SFT LoRA adapter served as `sft` (slurm/tau2_launch_l2_v3.sbatch "
                                   "VLLM_EXTRA_ARGS); user stays base Qwen3-8B; dev20 eval, 2 trials.", "boed-guess", guess_kw, sp["dev20"], 2, 3,
                                   "hosted_vllm/sft", tmpl, user_model=q),
    }


# --------------------------------------------------------------------------- S6 data runs (2026-11-26)
# Teacher = boed-script on boed_v4_tmpl_rollout (fixes in results/analysis/teacher_failures_s1.md + no repeated checks) with a 20 s
# scoring budget. 10-task MMS check (results/runs/s6cmp_62028716): v3 4/10 with check loops in 4 episodes, v4 3/10 with none.
# Data runs use customer (user-sim) temperature 0.7 (user ruling 2026-11-26); eval stays at 0. Every source is split into shards so
# one node runs 4 shards (one vLLM server per GPU, slurm/tau2_launch_node_v1.sbatch).
S6_TEACHER_KW = "{scorer: reach, time_budget_ms: 20000}"
S6_BOED = "configs/boed_v4_tmpl_rollout.yaml"
S6_USER_TEMP = 0.7
S6_SHARDS = 4


def shard_ids(ids: list[str], n: int) -> list[list[str]]:
    """Deal `ids` into n shards: sorted by (intent, id), then round-robin, so every shard gets the same intent mix (+-1 per intent).
    Shards are disjoint and their union is `ids`."""
    if n < 1:
        raise ValueError("n must be >= 1")
    out: list[list[str]] = [[] for _ in range(n)]
    for i, t in enumerate(sorted(ids, key=lambda t: (intent_of(t), t))):
        out[i % n].append(t)
    return out


def _cfg_s6(name: str, why: str, agent: str, agent_kwargs: str, ids: list[str], trials: int, seed: int, conc: int, model: str,
            user: str = "user_simulator", policy_temp: float = 0.0, user_model: str = "hosted_vllm/Qwen/Qwen3-8B",
            user_temp: float = S6_USER_TEMP, boed_config: str = S6_BOED) -> str:
    nt = "extra_body: {chat_template_kwargs: {enable_thinking: false}}"
    return ("# [telecom_boed] run config (immutable once used: add a new named config, never edit). S6, 2026-11-26. " + why + "\n"
            f"name: {name}\nstatus: ready\nagent: {agent}\nagent_kwargs: {agent_kwargs}\nuser: {user}\ndomain: telecom\nsplit: full\n"
            f"task_ids: {json.dumps(ids)}\nnum_trials: {trials}\nseed: {seed}\nmax_steps: 200\nmax_concurrency: {conc}\nmax_errors: 10\n"
            f"llm:\n  model: {model}\n  temperature: {policy_temp}\n  {nt}\n"
            f"user_llm:\n  model: {user_model}\n  temperature: {user_temp}\n  {nt}\n"
            f"boed_config: {boed_config}\neval_final: false\n")


def s6_task_sets(sp: dict) -> dict[str, list[str]]:
    """nonmms: every train-safe non-MMS task (train54 + pool); star: train54 + pool non-MMS (the student's own-success runs)."""
    nonmms = sorted(t for t in sp["train54"] + sp["pool"] if intent_of(t) != "mms_issue")
    star = sorted(set(sp["train54"]) | {t for t in sp["pool"] if intent_of(t) != "mms_issue"})
    return {"nonmms": nonmms, "star": star}


def s6_run_configs(sp: dict, shards: int = S6_SHARDS) -> dict[str, str]:
    """Sources A (more attempts), B (6 personas) and E (student successes), each in `shards` shards named <name>_s<i>of<n>."""
    from telecom_boed.tau2_ext.personas import PERSONAS, user_name
    q, sft = "hosted_vllm/Qwen/Qwen3-8B", "hosted_vllm/sft"
    ts = s6_task_sets(sp)
    t = "boed-script teacher on boed_v4_tmpl_rollout, 20 s budget, customer temp 0.7"
    base: list[tuple[str, str, str, str, list[str], int, int, int, str, str, float]] = [
        ("s6a_teacher_t07x4", f"Source A: {t}; non-MMS train-safe tasks, 4 trials.", "boed-script", S6_TEACHER_KW, ts["nonmms"], 4, 400, 8, q,
         "user_simulator", 0.0)]
    for p in PERSONAS:
        base.append((f"s6b_teacher_{p}", f"Source B: {t}; persona {p}; non-MMS train-safe tasks, 1 trial.", "boed-script", S6_TEACHER_KW,
                     ts["nonmms"], 1, 401, 8, q, user_name(p), 0.0))
    base.append(("s6e_star_sft_t07x4", "Source E: boed-guess on the SFT LoRA `sft` (sft_v1/epoch2), policy temp 0.7, customer temp 0.7; "
                 "train54 + non-MMS pool, 4 trials; only reward-1 episodes become rows.", "boed-guess", "{scorer: reach, time_budget_ms: 2000}",
                 ts["star"], 4, 402, 8, sft, "user_simulator", 0.7))
    out: dict[str, str] = {}
    for name, why, agent, kw, ids, trials, seed, conc, model, user, ptemp in base:
        for i, part in enumerate(shard_ids(ids, shards)):
            nm = f"{name}_s{i}of{shards}"
            out[nm] = _cfg_s6(nm, f"{why} Shard {i} of {shards}.", agent, kw, part, trials, seed, conc, model, user=user, policy_temp=ptemp)
    return out


def s6_smoke_configs(sp: dict, shards: int = S6_SHARDS, per_shard: int = 2) -> dict[str, str]:
    """Node-launcher smoke: the source-A setup on `per_shard` tasks per shard (first tasks of each shard_ids shard), 1 trial."""
    out: dict[str, str] = {}
    for i, part in enumerate(shard_ids(s6_task_sets(sp)["nonmms"], shards)):
        nm = f"s6smk_teacher_t07_s{i}of{shards}"
        out[nm] = _cfg_s6(nm, f"Node-launcher smoke (slurm/tau2_launch_node_v1.sbatch): source-A setup, {per_shard} tasks, shard {i} of {shards}.",
                          "boed-script", S6_TEACHER_KW, part[:per_shard], 1, 400, 2, "hosted_vllm/Qwen/Qwen3-8B")
    return out


def write_s6(shards: int = S6_SHARDS) -> list[str]:
    """Write the S6 configs; refuses to overwrite any existing one (configs are immutable)."""
    sp = load_splits()
    cfgs = {**s6_run_configs(sp, shards), **s6_smoke_configs(sp, shards)}
    clash = [n for n in cfgs if (RUNS_DIR / f"{n}.yaml").exists()]
    if clash:
        raise SystemExit(f"run configs exist (immutable): {clash[:3]}...")
    for n, text in cfgs.items():
        (RUNS_DIR / f"{n}.yaml").write_text(text)
    return sorted(cfgs)


S6_F1_N = 500
S6_F1_SEED = SEED + 61


def s6_unused_mms(sp: dict) -> list[str]:
    """Train-safe MMS ids never played (pool candidates by the build_splits rules, minus train54 and pool). Recomputed from the
    catalog with the same exclusions as build_splits: no test-40 id or fault set, no train74 id, no dev20 fault set."""
    tasks_p, split_p = paths.telecom_catalog_paths()
    catalog = json.loads(tasks_p.read_text())
    split = json.loads(split_p.read_text())
    t74, test40 = set(split["train"]), set(split["test"])
    dev_faults = {_faults(t) for t in sp["dev20"]}
    used = set(sp["train54"]) | set(sp["pool"]) | set(sp["dev20"])
    return sorted(t for t in branch_pool_task_ids(catalog, test40)
                  if intent_of(t) == "mms_issue" and t not in t74 and t not in used and _faults(t) not in dev_faults)


def s6_mms_configs(sp: dict, shards: int = S6_SHARDS) -> dict[str, str]:
    """Source C (v4 teacher, every unused MMS task, 1 trial) and F1 (oracle-teacher-shadow, a fixed S6_F1_N sample of the same
    pool), each sharded; plus a 2-task-per-shard F1 smoke. Customer temperature S6_USER_TEMP as the other S6 data runs."""
    mms = s6_unused_mms(sp)
    f1 = sorted(random.Random(S6_F1_SEED).sample(mms, min(S6_F1_N, len(mms))))
    q = "hosted_vllm/Qwen/Qwen3-8B"
    base = [("s6c_teacher_mms_t07", f"Source C: boed-script ({S6_BOED}), unused train-safe MMS tasks ({len(mms)}), 1 trial.",
             "boed-script", S6_TEACHER_KW, mms, 403, 16),
            ("s6f1_oracle_shadow_mms_t07", f"Source F1: privileged oracle-teacher-shadow (oracle acts, deployable v4 filter logs the "
             f"sidecar), {len(f1)} of the unused MMS tasks (seed {S6_F1_SEED}), 1 trial.", "oracle-teacher-shadow", "{max_reasks: 2}", f1,
             404, 16)]
    out: dict[str, str] = {}
    for name, why, agent, kw, ids, seed, conc in base:
        for i, part in enumerate(shard_ids(ids, shards)):
            nm = f"{name}_s{i}of{shards}"
            out[nm] = _cfg_s6(nm, f"{why} Shard {i} of {shards}.", agent, kw, part, 1, seed, conc, q)
            if agent == "oracle-teacher-shadow":
                sm = f"s6f1smk_oracle_shadow_s{i}of{shards}"
                out[sm] = _cfg_s6(sm, f"F1 node smoke: 2 tasks of F1 shard {i} of {shards}.", agent, kw, part[:2], 1, seed, 2, q)
    return out


def write_s6_mms(shards: int = S6_SHARDS) -> list[str]:
    cfgs = s6_mms_configs(load_splits(), shards)
    clash = [n for n in cfgs if (RUNS_DIR / f"{n}.yaml").exists()]
    if clash:
        raise SystemExit(f"run configs exist (immutable): {clash[:3]}...")
    for n, text in cfgs.items():
        (RUNS_DIR / f"{n}.yaml").write_text(text)
    return sorted(cfgs)


def write_all(force: bool = False) -> dict:
    sp = build_splits()
    if SPLIT_FILE.exists() and not force:
        raise SystemExit(f"{SPLIT_FILE} exists (splits are immutable; add a new name)")
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(sp, indent=1) + "\n")
    for name, text in run_configs(sp).items():
        p = RUNS_DIR / f"{name}.yaml"
        if p.exists() and not force:
            raise SystemExit(f"{p} exists (run configs are immutable)")
        p.write_text(text)
    return sp["counts"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--write-s6", action="store_true", help="write the S6 data-run configs (never overwrites)")
    ap.add_argument("--write-s6-mms", action="store_true", help="write the S6 source C + F1 configs (never overwrites)")
    a = ap.parse_args()
    if a.write_s6_mms:
        print("\n".join(write_s6_mms()))
    elif a.write_s6:
        print("\n".join(write_s6()))
    else:
        print(json.dumps(write_all(a.force) if a.write else build_splits()["counts"], indent=1))
