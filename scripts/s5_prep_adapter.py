#!/usr/bin/env python3
"""[telecom_boed] S5: copy a PEFT adapter dir (SFT epoch) with lora_dropout=0.0 for RL (verl loads it via actor_rollout_ref.model.lora_adapter_path).
The SFT adapter was saved with lora_dropout 0.05; that would stay active in the trainer's forward but not in vLLM, biasing the importance ratio.
Usage: s5_prep_adapter.py SRC_DIR DST_DIR   (needs adapter_config.json + adapter_model.safetensors; weights are copied unchanged)."""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for f in ("adapter_config.json", "adapter_model.safetensors"):
    if not (src / f).exists():
        raise SystemExit(f"missing {src / f}")
dst.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "adapter_config.json").read_text())
old = cfg.get("lora_dropout")
cfg["lora_dropout"] = 0.0
(dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
shutil.copyfile(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
print(f"wrote {dst} (lora_dropout {old} -> 0.0, r={cfg.get('r')}, alpha={cfg.get('lora_alpha')})")
