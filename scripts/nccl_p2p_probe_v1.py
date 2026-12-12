"""[telecom_boed] nccl_p2p_probe_v1: 2-rank NCCL send/recv + all_reduce of 256 MB between GPU 0 and GPU 1 (torch.distributed, torchrun).
Prints one line per rank: 'probe ok rank=<r> seconds=<s> gbps=<g>'. A hang is caught by the caller's timeout.
Why: in jobs 1545467/1545570 every split variant on rlab6 stalled in the first trainer->rollout NCCL push (both GPUs 100%, no [s5sync]),
while the same push took 0.24 s on rlab1 (split 14)."""
import os
import time

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
r = dist.get_rank()
torch.cuda.set_device(r)
x = torch.full((64 * 1024 * 1024,), float(r + 1), device="cuda")  # 256 MB fp32
dist.barrier()
t0 = time.time()
for _ in range(3):
    if r == 0:
        dist.send(x, 1)
    else:
        dist.recv(x, 0)
dist.all_reduce(x)
torch.cuda.synchronize()
dt = time.time() - t0
print(f"probe ok rank={r} seconds={dt:.3f} gbps={4 * x.numel() * 4 / dt / 1e9:.2f} p2p_disable={os.environ.get('NCCL_P2P_DISABLE', '')}", flush=True)
dist.destroy_process_group()
