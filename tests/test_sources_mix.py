"""[telecom_boed] S6 source tags (learn/sources.py) and the data mixer (learn/mix_data.py). CPU only."""
from __future__ import annotations

import json

import pytest

from telecom_boed.learn import mix_data as M
from telecom_boed.learn.sources import SOURCES, source_for_run


def test_source_for_run():
    assert source_for_run("s1_teacher_pool") == "teacher"
    assert source_for_run("s6a_teacher_t07x4_s0of4") == "attempts"
    assert source_for_run("s6b_teacher_terse_s3of4") == "persona"
    assert source_for_run("s6e_star_sft_t07x4_s1of4") == "star"
    assert source_for_run("s4_dagger_student_pool200") == "dagger_teacher"
    assert source_for_run("whatever") == "unknown"
    assert source_for_run("s1_teacher_pool", "oracle") == "oracle"
    with pytest.raises(ValueError):
        source_for_run("x", "nope")


def _write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_mix_caps_drop_and_default(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(a, [{"task_id": f"t{i}", "train_idx": [1, 2]} for i in range(5)])                     # no tag -> default teacher
    _write(b, [{"task_id": f"s{i}", "train_idx": [1], "source": "star"} for i in range(10)]
           + [{"task_id": "o", "train_idx": [1], "source": "oracle"}])
    rows, st = M.mix([str(a), str(b)], caps={"star": 3}, drop={"oracle"})
    assert st["rows_in_by_source"] == {"teacher": 5, "star": 10, "oracle": 1}
    assert st["rows_out_by_source"] == {"teacher": 5, "star": 3}
    assert st["turns_out"] == 5 * 2 + 3
    rows2, st2 = M.mix([str(a), str(b)], caps={"star": 3}, drop={"oracle"})
    assert st2["md5_rows"] == st["md5_rows"]  # seeded
    with pytest.raises(ValueError):
        M.mix([str(a)], caps={"bogus": 1}, drop=set())
    assert set(SOURCES) >= {"teacher", "star", "oracle"}
