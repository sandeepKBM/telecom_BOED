# Handoff telecom_boed
Generated: 2026-11-26T02:55:20-05:00
Repo root: /common/users/ss5772/ddl/telecom_boed
Current: main @ f95c746 gpu_sampler_report: GPU sampler + vLLM stats-line summary per launcher job
## Worktrees
(none)
## Slurm
queued/running: (none)
finished:
  1435974                      cdxneeds    COMPLETED   00:00:06      ilab4
  1435975                      cdxneeds    COMPLETED   00:00:14      ilab2
  1435976                      cdxneeds    COMPLETED   00:00:05      ilab1
## Local GPUs
- GPU 0: 10772 MiB, 23% util, owners: jhd79
- GPU 1: 10552 MiB, 61% util, owners: jhd79
- GPU 2: 10572 MiB, 66% util, owners: jhd79
- GPU 3: 8854 MiB, 84% util, owners: jhd79
- GPU 4: 8859 MiB, 46% util, owners: jhd79
- GPU 5: 9642 MiB, 88% util, owners: jhd79
- GPU 6: 8855 MiB, 51% util, owners: jhd79
- GPU 7: 7660 MiB, 73% util, owners: jhd79
## tmux sessions
(unavailable: command failed)
## Reports
(none)
## Open items
(none)
## Notes (agent-written interpretation)
# ddl / telecom_boed handoff notes (session ddl-78)

## Current task (user, 2026-11-26)
Design SFT and GRPO "properly", in a multi-GPU way (DDP or similar). Design first; no runs yet.
Rule: give facts, options and costs, critique with references; the user decides scope (memory critique-not-scoping).

## Facts gathered for the design
- SFT data `results/sft_data/sft_v1c`: 801 teacher episodes -> 269 kept (503 reward != 1, 29 tool errors), 4974 trained turns.
  Kept by intent: mobile_data 220/293, service 47/58, mms 2/450 (teacher rarely solves MMS).
- SFT `sft_v1`: torchrun DDP, 1 node x 4 A100-40GB, LoRA r64/a128, global batch 16 sequences, 2 epochs = 32 steps.
- S3 dev20 x2: teacher 0.40, base 0.05, SFT 0.125. SFT: valid tool calls 1.0, 28/40 end at max_steps (repeats a check), guess Brier no
  better than base. Table: `results/runs/s3s2_61434047/guess_eval_s3.md`.
- S4 DAgger: s4t/s4p FAILED (11-16 21:20); reruns s4t2 61450721 and s4p2 61450722 COMPLETED. Results only on Perlmutter
  `$SCRATCH/ddl/telecom_boed/runs/s4{t2,p2}_*/s4_dagger_student_*/{results.json,sidecar.jsonl}`; not synced, not analysed,
  build_dagger not run, no retrain.
- GRPO: smoke `grposmk` 61450576 FAILED: "Engine core initialization failed" in vLLMHttpServer (verl colocated rollout); root cause
  not found yet. Log: CFS `.../ddl/telecom_boed/logs/grposmk-61450576.err`. Config `configs/verl/s5_grpo_basic.yaml`
  (10 tasks x n=8, lr 5e-6, no KL, 20 steps, FSDP 4 GPU, gpu_memory_utilization 0.45, max_mod
## Resume
Base rules: /common/users/ss5772/codex_tools/base/AGENTS.md
Start a fresh session in /common/users/ss5772/ddl/telecom_boed and say: "Read /common/users/ss5772/ddl/telecom_boed/docs/status/2026-11-26_handoff_auto.md and continue from its open items."
