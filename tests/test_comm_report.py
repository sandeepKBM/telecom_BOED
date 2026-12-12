"""[telecom_boed] scripts/s5_comm_report.py on synthetic split-run logs: tables, ratios, "-" for missing data, skipped steps."""
import importlib.util
import json
import os

SPEC = importlib.util.spec_from_file_location("s5_comm_report", os.path.join(os.path.dirname(__file__), "..", "scripts", "s5_comm_report.py"))
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)

PFX = "\x1b[36m(SplitTaskRunner pid=12)\x1b[0m "


def _log_a():
    return "\n".join([
        "noise line",
        "[s5sync] mode=full bytes=16000000000 seconds=8.000 n_tensors=400 lora_B_abs=0 abs_sum=1.5e9 step=0",
        "[s5sync] mode=full bytes=16000000000 seconds=10.000 n_tensors=400 lora_B_abs=0 abs_sum=1.6e9 step=1",
        "[s5sync-mgr] total_seconds=12.5 step=1",
        PFX + "step:1 - training/global_step:1 - timing_s/gen:40.5 - timing_s/generate_async:38.0 - timing_s/update_actor:20.0 - "
              "timing_s/update_weights:12.0 - timing_s/sync_rollout_weights:12.2 - timing_s/step:80.0 - actor/loss:0.1",
    ])


def _log_b():
    return "\n".join([
        "[s5sync] mode=adapter bytes=400000000 seconds=0.500 n_tensors=224 lora_B_abs=3.2 abs_sum=0 step=0 wire=native bytes_native=400000000",
        "[s5sync] mode=adapter bytes=200000224 seconds=0.250 n_tensors=224 lora_B_abs=3.3 abs_sum=0 step=1 wire=fp8 bytes_native=400000000 fp8_max_abs_err=0.0021",
        "[s5sync-rx] mode=adapter n_tensors=224 bytes=200000224 lora_B_abs=3.29 step=1 wire=fp8",
        "[s5sync] skipped step=2 every=3",
        "step:1 - timing_s/gen:30.0 - timing_s/step:60.0",
    ])


def _mk(tmp_path, name, text):
    d = tmp_path / name
    d.mkdir()
    (d / "main.log").write_text(text)
    return str(d)


def test_single_run_tables(tmp_path):
    a = _mk(tmp_path, "a", _log_a())
    rep = R.build(a)
    assert rep["modes"] == ["full"] and rep["totals"]["bytes"] == 32_000_000_000 and rep["totals"]["seconds"] == 18.0
    r1 = {r["step"]: r for r in rep["rows"]}["1"]
    assert abs(r1["gbps"] - 1.6) < 1e-9 and r1["mgr_seconds"] == 12.5 and abs(r1["mgr_gbps"] - 1.28) < 1e-9
    assert r1["t_gen"] == 40.5 and r1["t_update_weights"] == 12.0 and abs(r1["push_frac_of_step"] - 0.15) < 1e-9
    r0 = {r["step"]: r for r in rep["rows"]}["0"]
    assert "t_gen" not in r0 and "mgr_seconds" not in r0          # nothing invented for the initial sync
    md = R.render(rep)
    assert "| 0 | yes | full |" in md and "| 1 |" in md and "-" in md


def test_compare_and_skipped(tmp_path):
    a, b = _mk(tmp_path, "a", _log_a()), _mk(tmp_path, "b", _log_b())
    assert R.main([b, a, "--compare-out", str(tmp_path / "cmp")]) == 0      # order given B, A: roles come from the push mode
    c = json.load(open(tmp_path / "cmp.json"))
    assert c["A"] == a and c["B"] == b
    rows = {r["step"]: r for r in c["rows"]}
    assert abs(rows["0"]["bytes_ratio_B_over_A"] - 400_000_000 / 16_000_000_000) < 1e-12
    assert abs(rows["1"]["sec_ratio_B_over_A"] - 0.25 / 10.0) < 1e-12
    assert abs(c["total"]["bytes_ratio_B_over_A"] - 600_000_224 / 32_000_000_000) < 1e-12
    rep_b = json.load(open(os.path.join(b, "comm_report.json")))
    sk = {r["step"]: r for r in rep_b["rows"]}["2"]
    assert sk["skipped"] is True and sk["pushed"] is False and rep_b["totals"]["n_skipped"] == 1
    md = open(os.path.join(b, "comm_report.md")).read()
    assert "skipped" in md and "0.0021" in md and (tmp_path / "cmp.md").exists() and os.path.exists(os.path.join(a, "comm_report.md"))


def test_empty_log(tmp_path):
    d = _mk(tmp_path, "e", "nothing here\n")
    assert R.main([d]) == 0 and "No `[s5sync]`" in open(os.path.join(d, "comm_report.md")).read()
