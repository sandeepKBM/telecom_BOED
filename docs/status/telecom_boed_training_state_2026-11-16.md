
## Update 2026-11-16 (join key, S1 data, SFT submitted)
- Old S1 runs (61393467/8) could not be joined to their sidecars (8.7%): the teacher's agent text repeats across tasks. Fix: every sidecar record
  now logs `parse.in_sha` (sha1 of the agent-visible input of the turn; `tau2_ext/agents.input_sha`, `note_input` on all agent paths);
  `learn/build_sft.match_by_input` joins on it exactly; exact-duplicate repeats are paired only when their parse/top-k content is identical.
  Tests: `tests/test_learn_joinkey.py`. Backups: `.scratch/s0_joinkey_backup/`.
- Reruns with the key: s1a2 61395774, s1p2 61395775, s3b2 61395776 (all rc 0). Join 801/801.
- SFT data `results/sft_data/sft_v1c/` (md5 d5e46fec6767aeb934607df5829d7a0f; numbers in sft_stats.json). Teacher rarely solves MMS, so MMS is nearly absent.
- S3 baselines: `results/runs/s3b2_61395776/guess_eval.md` (machine-written).
- Full SFT: Perlmutter 61416896 (TAG=sft_v1, 2 epochs). Next: S3 SFT arm with v3 + LoRA `sft_v1/epoch2`, then guess_eval on all three arms.
- SFT 61416896 done (32 steps, rc 0). S3 SFT arm: 61431895 timed out (partial, kept as results/runs/s3s_61431895); rerun 61434047 rc 0.
  Three-arm S3 table: `results/runs/s3s2_61434047/guess_eval_s3.md` (machine-written). Main failure of the SFT arm: max_steps loops (repeats a check action).
