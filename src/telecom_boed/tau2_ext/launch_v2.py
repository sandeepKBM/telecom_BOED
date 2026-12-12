"""[telecom_boed] v2 of tau2_ext/launch.py (immutable): same entry point, stricter RAW-CLI test-40 guard. Config mode is unchanged
(it still calls launch.run_config / launch._guard_config, driven by the config's eval_final).

    python -m telecom_boed.tau2_ext.launch_v2 [--eval-final] --tau2-cli -- run --domain telecom ...
    python -m telecom_boed.tau2_ext.launch_v2 --config configs/runs/<name>.yaml

Raw-CLI guard (v1 only refused `--task-split-name test`). Without --eval-final this refuses, for a `run` command:
  * any split in register.TEST_BEARING_SPLITS (test, base, small, full), in the `--task-split-name X` and `--task-split-name=X` forms
    (and any unambiguous argparse prefix such as `--task-split`);
  * a MISSING split flag: tau2's default split is `base`, which contains test-40.
`--workers=N` (N != 0) is refused too (v1 only saw the two-token form). All v1 guards (data dir outside the clone, tau2 not imported
early) still run first.
"""
from __future__ import annotations

import argparse
import os
import sys

from telecom_boed import paths
from telecom_boed.tau2_ext import launch as v1
from telecom_boed.tau2_ext import register

SPLIT_FLAG = "--task-split-name"
_PREFIXES = tuple(SPLIT_FLAG[:i] for i in range(len("--task-s"), len(SPLIT_FLAG) + 1))  # --task-s ... --task-split-name


def _split_values(tau2_args: list[str]) -> list[str] | None:
    """Values given to the split flag (all occurrences), or None when the flag is absent."""
    vals: list[str] = []
    for i, a in enumerate(tau2_args):
        name, eq, val = a.partition("=")
        if name in _PREFIXES:
            if eq:
                vals.append(val)
            elif i + 1 < len(tau2_args):
                vals.append(tau2_args[i + 1])
            else:
                vals.append("")
    return vals or None


def _guard(tau2_args: list[str], eval_final: bool) -> None:
    v1._guard(tau2_args, eval_final)  # data dir, early tau2 import, v1 split + workers checks
    for a in tau2_args:
        if a.partition("=")[0] == "--workers" and "=" in a and a.partition("=")[2] != "0":
            raise SystemExit("launch: --workers must be 0 (in-process patches/registrations)")
    if eval_final or not tau2_args or tau2_args[0] != "run":
        return
    vals = _split_values(tau2_args)
    if vals is None:
        raise SystemExit("launch: no --task-split-name given; tau2's default split `base` contains test-40 (pass a safe split or --eval-final)")
    for v in vals:
        if v in register.TEST_BEARING_SPLITS or v == "":
            raise SystemExit(f"launch: split {v!r} contains test-40 and requires --eval-final")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" in argv and "--" not in argv:
        ap = argparse.ArgumentParser(prog="telecom_boed.tau2_ext.launch_v2")
        ap.add_argument("--config", required=True, help="run config yaml (name under configs/runs/ or a path)")
        res = v1.run_config(ap.parse_args(argv).config)
        print(f"launch_v2: done, {len(res.simulations)} simulations -> {os.environ['TAU2_DATA_DIR']}/simulations/")
        return
    if "--" not in argv:
        raise SystemExit("usage: launch_v2 [--eval-final] --tau2-cli -- <tau2 args> | launch_v2 --config <run.yaml>")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(prog="telecom_boed.tau2_ext.launch_v2")
    ap.add_argument("--tau2-cli", action="store_true", required=True)
    ap.add_argument("--eval-final", action="store_true", help="allow test-bearing splits (test-40)")
    opts = ap.parse_args(argv[:cut])
    tau2_args = argv[cut + 1:]
    _guard(tau2_args, opts.eval_final)
    paths.assert_catalog_pins()
    from telecom_boed.env import tau2_patches  # imports tau2 (after the data-dir guard)

    tau2_patches.apply()
    v1._write_meta(v1._run_meta(tau2_args, list(tau2_patches.PATCHES), {"launcher": "launch_v2", "eval_final": opts.eval_final}))
    from tau2 import cli

    sys.argv = ["tau2", *tau2_args]
    cli.main()


if __name__ == "__main__":
    main()
