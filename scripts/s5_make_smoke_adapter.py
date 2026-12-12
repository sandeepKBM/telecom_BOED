#!/usr/bin/env python3
"""[telecom_boed] S5 local smoke: a fresh PEFT LoRA for a small base model (the SFT adapters are for Qwen3-8B).
Same rank/alpha/modules as sft_train (r64, a128, q/k/v/o/gate/up/down), lora_dropout 0 (as scripts/s5_prep_adapter.py), default init
(lora_B = 0, so the adapted policy equals the base model). Pipeline smoke only: it says nothing about SFT quality.
Usage: s5_make_smoke_adapter.py BASE_MODEL_DIR DST_DIR"""
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> int:
    base, dst = sys.argv[1], Path(sys.argv[2])
    if (dst / "adapter_model.safetensors").exists():
        print(f"exists: {dst}")
        return 0
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    pm = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    pm.save_pretrained(str(dst))
    n = sum(1 for k in pm.state_dict() if "lora_" in k)
    print(f"saved {dst} lora_tensors={n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
