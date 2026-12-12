"""[telecom_boed] Fix 4b: s5_group_diversity_v2 groups by (step, uid) and separates discarded from kept groups; agent loop v2 dump row fields. CPU only."""
import importlib.util
import json
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("gd2", ROOT / "scripts" / "s5_group_diversity_v2.py")
G = importlib.util.module_from_spec(sp)
sp.loader.exec_module(G)


def _row(task, uid, t, reward, text="x", excluded=""):
    return {"task_id": task, "uid": uid, "t_end": t, "reward": reward, "excluded": excluded, "messages": [{"role": "assistant", "content": text}]}


def test_refill_reuses_uid_and_is_split_into_discarded_and_kept(tmp_path):
    rows = [_row("T1", "u1", 1.0 + i, 0.0) for i in range(4)]                                   # flat first draw (discarded)
    rows += [_row("T2", "u1", 10.0 + i, float(i % 2), text=str(i)) for i in range(4)]            # replacement, same uid (kept)
    rows += [_row("T1", "u2", 2.0 + i, float(i % 2), text=str(i)) for i in range(4)]            # same task_id in ANOTHER step/uid: v1 would merge it with u1's T1
    gs = G.split_groups(rows)
    st = {(g["uid"], g["task"]): g["status"] for g in gs}
    assert st == {("u1", "T1"): "discarded", ("u1", "T2"): "kept", ("u2", "T1"): "kept"}
    d = [G.stats(g) for g in gs]
    kept = [r for r in d if r["status"] == "kept"]
    assert len(kept) == 2 and all(r["n"] == 4 and r["mixed"] for r in kept)
    assert [r for r in d if r["status"] == "discarded"][0]["mixed"] is False


def test_excluded_rows_counted_and_left_out_of_stats():
    rows = [_row("T", "u", 1.0, 1.0, "a"), _row("T", "u", 2.0, 0.0, "b"), _row("T", "u", 3.0, 0.0, "c", excluded="eval_error")]
    s = G.stats(G.split_groups(rows)[0])
    assert s["n"] == 3 and s["n_valid"] == 2 and s["excluded"] == 1 and s["distinct"] == 2 and s["rewards"] == [1.0, 0.0]


def test_flat_kept_group_reported_as_is():
    rows = [_row("T", "u", float(i), 0.0) for i in range(4)]
    s = G.stats(G.split_groups(rows)[0])
    assert s["status"] == "kept" and s["mixed"] is False


def test_legacy_rows_without_uid():
    gs = G.split_groups([{"task_id": "T", "reward": 1.0, "messages": []}])
    assert gs[0]["status"] == "legacy"


def test_cli_end_to_end(tmp_path, capsys, monkeypatch):
    d = tmp_path / "run" / "episodes"
    d.mkdir(parents=True)
    rows = [_row("T1", "u1", 1.0 + i, 0.0) for i in range(2)] + [_row("T2", "u1", 9.0 + i, float(i)) for i in range(2)]
    (d / "episodes_1.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "run")])
    assert G.main() == 0
    out = capsys.readouterr().out
    assert "Summary kept: 1 groups" in out and "Summary discarded: 1 groups" in out


def test_dump_row_fields():
    from telecom_boed.learn.tau2_agent_loop_v2 import dump_row
    res = types.SimpleNamespace(stats={"excluded": "eval_error"}, to_dict=lambda: {"task_id": "T", "reward": 0.0})
    r = dump_row(res, 1.5, None, "abc", 123.0)
    assert r["uid"] == "abc" and r["t_end"] == 123.0 and r["excluded"] == "eval_error" and r["wall_s"] == 1.5 and "debug_reward" not in r
