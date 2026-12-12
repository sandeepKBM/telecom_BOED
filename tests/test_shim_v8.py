"""[telecom_boed] shim vllm031_v8: with S5_DYN_SAMPLE=1 the import hook wraps verl's AgentLoopManager.generate_sequences, and a
missing S5_DYN_POOL fails at import with a clear message. (The splice logic itself: tests/test_grpo_sampling.py.)"""
import os
import subprocess
import sys

import pytest

pytest.importorskip("verl.experimental.agent_loop.agent_loop")
SHIM = os.path.join(os.path.dirname(__file__), "..", "shims", "vllm031_v8")
POOL = os.path.join(os.path.dirname(__file__), "..", "results", "grpo_tasks", "smoke", "s5_smoke.jsonl")
CODE = ("import verl.experimental.agent_loop.agent_loop as m; M = m.AgentLoopManager; "
        "print('WRAPPED', getattr(M, '_s5dyn', False), M.generate_sequences.__name__, hasattr(M.generate_sequences, '__wrapped__'))")


def _run(env_extra):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.abspath(SHIM)] + [p for p in sys.path if p]), **env_extra}
    env.pop("S5_DYN_POOL", None) if "S5_DYN_POOL" not in env_extra else None
    return subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=240)


def test_wrapped_when_on():
    r = _run({"S5_DYN_SAMPLE": "1", "S5_DYN_POOL": os.path.abspath(POOL)})
    assert "WRAPPED True generate_sequences True" in r.stdout, r.stderr[-2000:]


def test_unchanged_when_off():
    r = _run({"S5_DYN_SAMPLE": "0"})
    assert "WRAPPED False" in r.stdout, r.stderr[-2000:]


def test_missing_pool_raises():
    r = _run({"S5_DYN_SAMPLE": "1", "S5_DYN_POOL": "/nonexistent.jsonl"})
    assert r.returncode != 0 and "needs S5_DYN_POOL" in r.stderr
