"""[telecom_boed] S0 C7: LoRA SFT of Qwen3-8B on guess+action episodes (torchrun DDP, 1 node x 4 A100-40GB). Env: ddl-verl on Perlmutter.

Launch: slurm/sft_pm.sbatch (torchrun -m telecom_boed.learn.sft_train --data DATA.jsonl --tag TAG [--max_steps N] [--epochs E]).
Data: build_sft rows -> learn/render.render_episode (one sequence per episode, labels on T_k only; per-decision fallback samples).

Assumptions stated up front (AGENTS.md rule): global batch = 16 sequences/step (4 ranks x grad-accum 4, 1 sequence per GPU per micro-step), the
epoch's last partial batch is dropped (DDP needs equal work per rank); lr 1e-4 (no scaling rule), wd 0, warmup 3% then cosine to 0, clip 1.0,
bf16 base + fp32 LoRA (peft default), LoRA r=64 alpha=128 dropout 0.05 on q,k,v,o,gate,up,down, seed 0, sdpa, gradient checkpointing (non-reentrant).
Loss = sum of token CE over target tokens in the GLOBAL batch / their count. lm_head is applied ONLY at label positions (`sliced_lm_loss`,
chunked + checkpointed) so the 16k x 151k logits never exist.
Outputs: $SCRATCH/ddl/telecom_boed/sft/<tag>/epoch<k>/ (peft adapter), log.jsonl (rank 0: step, loss, lr, grad_norm, tokens/s), train_args.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------- loss
def _chunk_ce_sum(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy((h @ w.t()).float(), y, reduction="sum")


def sliced_lm_loss(hidden: torch.Tensor, lm_head_weight: torch.Tensor, labels: torch.Tensor, chunk: int = 1024) -> tuple[torch.Tensor, int]:
    """(sum of next-token CE over label positions, n target tokens). hidden [B,T,H], labels [B,T] with -100 = no loss (labels[t] is the token AT
    position t; position t-1 predicts it, as in HF causal LM). lm_head is applied only where a label exists, in checkpointed chunks."""
    h = hidden[:, :-1, :]
    y = labels[:, 1:]
    m = y != -100
    hs, ys = h[m], y[m]
    n = int(ys.numel())
    if n == 0:
        return hidden.sum() * 0.0, 0
    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, n, chunk):
        hc, yc = hs[s:s + chunk], ys[s:s + chunk]
        if torch.is_grad_enabled() and hc.requires_grad:
            total = total + checkpoint(_chunk_ce_sum, hc, lm_head_weight, yc, use_reentrant=False)
        else:
            total = total + _chunk_ce_sum(hc, lm_head_weight, yc)
    return total, n


class Trainee(torch.nn.Module):
    """forward(input_ids [1,T], labels [1,T]) -> summed CE (float32 scalar). `core` = a *ForCausalLM (possibly peft-wrapped base)."""

    def __init__(self, core: torch.nn.Module):
        super().__init__()
        self.core = core

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        lm = self.core.get_base_model() if hasattr(self.core, "get_base_model") else self.core
        hidden = lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss, _ = sliced_lm_loss(hidden, lm.lm_head.weight, labels)
        return loss


# --------------------------------------------------------------------------- data
def load_samples(data: str, tok_dir: str, max_len: int) -> tuple[list[Any], dict]:
    from telecom_boed.learn import render as R

    tok = R.load_tokenizer(tok_dir)
    samples: list[Any] = []
    st = {"episodes": 0, "episode_mode": 0, "turn_mode_episodes": 0, "dropped_too_long": 0, "joint_mismatch": 0}
    with open(data) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            st["episodes"] += 1
            ss, s = R.render_episode(tok, row["messages"], row["tools"], row["train_idx"], max_len=max_len)
            st["dropped_too_long"] += s["dropped_too_long"]
            st["joint_mismatch"] += s["joint_mismatch"]
            st["episode_mode" if s["mode"] == "episode" else "turn_mode_episodes"] += 1
            samples += [x for x in ss if x.n_target > 0]
    st["samples"] = len(samples)
    st["target_tokens"] = sum(x.n_target for x in samples)
    st["total_tokens"] = sum(len(x.input_ids) for x in samples)
    return samples, st


def batches(n: int, per_step: int, epoch: int, seed: int) -> list[list[int]]:
    """Global batches of `per_step` sample indices (same on every rank); the last partial batch is dropped."""
    idx = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(idx)
    return [idx[i:i + per_step] for i in range(0, n - per_step + 1, per_step)]


def cosine_lr(step: int, total: int, base: float, warmup_frac: float = 0.03) -> float:
    w = max(1, int(round(warmup_frac * total)))
    if step < w:
        return base * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


# --------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tok_dir", default=None, help="tokenizer dir; default = the HF cache snapshot of --model")
    ap.add_argument("--out_root", default=os.path.join(os.environ.get("SCRATCH", "."), "ddl/telecom_boed/sft"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=None, help="stop after this many optimizer steps (smoke: 20)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seqs_per_step", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--pretok", default=None, help="prefix of a learn.pretok build of --data (skips rendering; checked against data/tokenizer/max_len)")
    a = ap.parse_args(argv)

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if world > 1:
        if dev.type == "cuda":
            torch.cuda.set_device(local)
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo")
    assert a.seqs_per_step % world == 0, f"seqs_per_step {a.seqs_per_step} must be divisible by world size {world}"
    accum = a.seqs_per_step // world
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    tok_dir = a.tok_dir
    if tok_dir is None:
        from telecom_boed.learn.render import find_tokenizer_dir

        found = find_tokenizer_dir(a.model)
        tok_dir = str(found) if found else a.model
    if a.pretok:
        from telecom_boed.learn import pretok

        samples, dstats = pretok.load(a.pretok, a.data, tok_dir if os.path.isdir(tok_dir) else None, a.max_len)
    else:
        samples, dstats = load_samples(a.data, tok_dir, a.max_len)
    if len(samples) < a.seqs_per_step:
        raise SystemExit(f"only {len(samples)} samples for a global batch of {a.seqs_per_step}")
    steps_per_epoch = len(samples) // a.seqs_per_step
    total_steps = steps_per_epoch * a.epochs
    if a.max_steps is not None:
        total_steps = min(total_steps, a.max_steps)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, target_modules=list(TARGET_MODULES),
                                             task_type="CAUSAL_LM"))
    model.to(dev)
    trainee = Trainee(model)
    ddp = DDP(trainee, device_ids=[local] if dev.type == "cuda" else None, find_unused_parameters=False) if world > 1 else trainee
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    out = Path(a.out_root) / a.tag
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "train_args.json").write_text(json.dumps({**vars(a), "world": world, "accum": accum, "steps_per_epoch": steps_per_epoch,
                                                          "total_steps": total_steps, "data_stats": dstats}, indent=1) + "\n")
        print(f"[sft] samples={len(samples)} steps/epoch={steps_per_epoch} total_steps={total_steps} world={world} accum={accum} {dstats}", flush=True)
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    step = 0
    model.train()
    for epoch in range(a.epochs):
        for gb in batches(len(samples), a.seqs_per_step, epoch, a.seed):
            if step >= total_steps:
                break
            t0 = time.time()
            mine = gb[rank::world]
            n_local = sum(samples[i].n_target for i in mine)
            n_t = torch.tensor([float(n_local), float(sum(len(samples[i].input_ids) for i in mine))], device=dev)
            if world > 1:
                dist.all_reduce(n_t)
            n_global, tok_global = float(n_t[0]), float(n_t[1])
            lr = cosine_lr(step, total_steps, a.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = torch.zeros((), device=dev)
            for j, i in enumerate(mine):
                s = samples[i]
                ids = torch.tensor([s.input_ids], device=dev)
                lab = torch.tensor([s.labels], device=dev)
                sync = j == len(mine) - 1
                ctx = ddp.no_sync() if (world > 1 and not sync) else _Null()
                with ctx:
                    l = ddp(ids, lab)
                    (l * (world / n_global)).backward()  # DDP averages grads over ranks: x world turns it into the global per-token mean
                loss_sum += l.detach()
            if world > 1:
                dist.all_reduce(loss_sum)
            gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if rank == 0:
                rec = {"step": step, "epoch": epoch, "loss": float(loss_sum) / n_global, "lr": lr, "grad_norm": float(gn),
                       "target_tokens": n_global, "tokens_per_s": tok_global / (time.time() - t0)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[sft] {rec}", flush=True)
        if rank == 0:
            model.save_pretrained(str(out / f"epoch{epoch + 1}"))
        if step >= total_steps:
            if rank == 0 and a.max_steps is not None:
                model.save_pretrained(str(out / f"step{step}"))
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *e: Any) -> None:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
