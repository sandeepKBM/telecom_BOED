# Handoff telecom_boed
Generated: 2026-11-01T13:52:25-05:00
Repo root: /common/users/ss5772/ddl/telecom_boed
Current: main @ fdf36a3 Pre-P3 tests: boed-script agent, per-type compliance, rollout leaf, transfer penalty
## Worktrees
(none)
## Slurm
queued/running:
  883893 cpujob PENDING 0:00  AssocGrpNodeLimit
  884711 cpujob PENDING 0:00  AssocGrpNodeLimit
  759876 jenga_cap_llm PENDING 0:00  JobHeldUser
  876104 jenga_cap_llm_ada RUNNING 1-17:10:21 ilab3 None
  876108 jenga_ada_hold RUNNING 1-17:07:51 ilab3 None
finished:
  880837                         cpujob      TIMEOUT   02:00:20      ilab3
  881108                         cpujob      TIMEOUT   02:00:22      ilab3
  883606                  t45x_y3t_Y30T    COMPLETED   00:12:03      ilab3
  883607                  t45x_y3t_Y30T    COMPLETED   00:00:22      ilab3
  883867                         cpujob CANCELLED b+   00:00:00 None assi+
  884710                         cpujob CANCELLED b+   00:00:00 None assi+
  886101                 t45x_cln30_C30       FAILED   00:00:12      ilab3
  886106                 t45x_cln10_C10       FAILED   00:00:11      ilab3
  886232                 t45x_cln30_C30    COMPLETED   01:45:18      ilab3
  886236                 t45x_cln10_C10    COMPLETED   00:00:22      ilab3
## Local GPUs
- GPU 0: 1 MiB, 0% util, owners: (none)
- GPU 1: 336 MiB, 95% util, owners: st1122
- GPU 2: 328 MiB, 7% util, owners: st1122
- GPU 3: 308 MiB, 7% util, owners: st1122
- GPU 4: 308 MiB, 7% util, owners: st1122
- GPU 5: 310 MiB, 7% util, owners: st1122
- GPU 6: 312 MiB, 7% util, owners: st1122
- GPU 7: 312 MiB, 19% util, owners: st1122
## tmux sessions
- boxoff
- eyawkeep
- ilabujobs
- ilabukeep
- ilabuwatch
- jwatch
- lunasvc
- tower
- tower30
- towerbe
- towerops
## Reports
(none)
## Open items
(none)
## Notes (agent-written interpretation)
## Interpretation (2026-11-01 ~14:00 EST, written by the agent)
- Pre-P3 Tests 1/2 + 3 additions implemented, committed fdf36a3 (telecom_boed, pushed), synced to CFS (md5 checked).
- CPU perfect-user upper bound, l2x train-20 (results/cpu_fakeuser/2026-11-01_l2x20/summary.md, machine-written):
  dug 0/20, reach 0/20, transfer_penalty alone 0/20 (all transfer on decision 1: horizon problem), manual-order floor 20/20
  (21.3 turns/success), fraction leaf 9/20, rollout leaf 20/20 (17.8), rollout + template compliance 20/20 (18.1). FA 0 everywhere.
- Rollout design fixes found on CPU (all in decide/rollout_leaf.py): pay every walked step (optimistic oracle base policy made
  reads look best); redo done steps whose target still fails; no verify cost once v; exact weighted sum for <=64 particles
  (8-sample noise ~ one turn's lambda); prune no-effect actions; budget fallback = base policy (cold first decision timed out).
- Transfer scoring: dug already charges -c_esc per fixable particle inside EU (its 0.0 is a gain vs the current best terminal);
  reach gave fixable transfer 0 -> new switch transfer_penalty. Alone it changes nothing (eta escalation + horizon).
- Template compliance fit (native r1b+r1d, scripts/usersim_fidelity.py): mutating 1535/1880 = 0.816, read 1122/1312 = 0.855
  (results/usersim/teacher_template_fit_2026-11-01). Qwen fit stays 0.338/0.672 for ctrl arms (boed_v2_umfit).
- GPU (user approved 7 arms, ~2.1 GPU-h ~0.53 node-h): smoke job 60655017 (r2t_smoke, 7 x 5
## Resume
Base rules: /common/users/ss5772/codex_tools/base/AGENTS.md
Start a fresh session in /common/users/ss5772/ddl/telecom_boed and say: "Read /common/users/ss5772/ddl/telecom_boed/docs/status/2026-11-01_handoff_auto.md and continue from its open items."
