"""[telecom_boed] lora_ckpt_sync_v4: pads the peft-config sentinel (uint8 JSON) to a multiple of PAD bytes.

verl's NCCL checkpoint engine packs the stream items back to back in one uint8 bucket, with no alignment. The receiver
(checkpoint_engine/base.py merge_weight_chunks) views each item as its dtype in place. An odd-length sentinel (split try 9:
1153 bytes) puts the first bf16 LoRA tensor at an odd byte offset, and `view(bfloat16)` raises "storage_offset() must be
divisible by 2/4". Padding the JSON with trailing spaces keeps every later item aligned: LoRA tensors and fp8 scale/value
pairs all have byte sizes that are multiples of 4. The receiver needs no change: json.loads ignores trailing whitespace.

install() replaces lora_ckpt_sync.encode_peft_config. Every encoder call (v1, v2 and v3 streams) looks the name up on that
module at call time, so the padded encoder reaches all of them. Call install() in the process that builds the stream (the
trainer actor); split_worker_v4 does that at import.
"""
from __future__ import annotations

import json

from telecom_boed.learn import lora_ckpt_sync as S

PAD = 16  # >= the largest dtype itemsize on the wire (fp32 = 4); 16 also keeps 16-byte vector loads aligned
_ORIG = S.encode_peft_config


def encode_peft_config_padded(cfg: dict):
    import torch
    raw = json.dumps(cfg, default=S._json_default).encode()
    raw += b" " * (-len(raw) % PAD)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def install() -> None:
    S.encode_peft_config = encode_peft_config_padded


def installed() -> bool:
    return S.encode_peft_config is encode_peft_config_padded
