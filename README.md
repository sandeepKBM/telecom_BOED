# telecom_boed: distributed training of a telecom support agent

This repository trains a customer-support agent for the telecom domain of [τ²-bench](https://github.com/sierra-research/tau2-bench).
The agent is Qwen3-8B with a LoRA adapter. It talks to a simulated customer, reads and changes account state through
tools, guides the customer through fixes on their phone, and finds the faults behind a problem. Each turn it also
writes its current guess of the active faults.

Course project for Distributed Deep Learning. The training and data runs use NERSC Perlmutter (A100 40 GB, 4 per node);
smokes and evaluations also run on smaller local GPU nodes.

## Pipeline

```
scripted teacher ──► LoRA SFT ──► DAgger ──► GRPO on verl ──► evaluation
 (data episodes)     (DDP, 4 GPU)  (teacher labels    (FSDP trainer +      (vLLM + LoRA)
                                    student states)    vLLM rollouts)
```

| Stage | What it does | Main code |
|---|---|---|
| Teacher | The `boed-script` agent plays training tasks; successful episodes become SFT data | `src/telecom_boed/tau2_ext/`, `slurm/tau2_launch_*.sbatch` |
| SFT | LoRA r=64, alpha=128 on all attention and MLP projections; DDP over 4 GPUs | `src/telecom_boed/learn/{build_sft,mix_data,pretok,sft_train}.py` |
| DAgger | The SFT student plays, the teacher labels the states it reaches, and the rows are added to the SFT data | `src/telecom_boed/tau2_ext/dagger_agent.py`, `src/telecom_boed/learn/build_dagger.py` |
| GRPO | Groups of episodes per task, with the final task outcome as the only reward | `src/telecom_boed/learn/{tau2_agent_loop*,split_main*,lora_ckpt_sync*}.py`, `configs/verl/` |
| Evaluation | Repeated episodes per task; pass^k and fault-guess reports | `scripts/guess_eval_v2.py`, `scripts/telecom_status.py` |

### GRPO layout

- **1 node:** the verl trainer and the vLLM rollout servers share the same 4 GPUs (`slurm/grpo_pm_v14.sbatch`).
- **2 nodes:** node A runs the verl FSDP trainer on 4 GPUs. Node B runs 4 vLLM rollout workers, one per GPU. Both nodes are in
  one Ray cluster (`slurm/grpo_pm_split2n_v5.sbatch`).
- **Weight push:** after an update, only the LoRA tensors go from trainer to rollout workers, over NCCL. They are sent in the
  trainer's own dtype, or in FP8 with `S5_SYNC_DTYPE=fp8`. The base weights never move.
- The customer simulator is the base Qwen3-8B, served by the same vLLM workers without the adapter.

## Setup

The launchers expect this repository at `<root>/telecom_boed` and are submitted from `<root>`. Account names and paths
in the scripts are those of the authors; change them for your own system.

```bash
bash telecom_boed/scripts/setup_perlmutter.sh     # Perlmutter: pinned τ²-bench clone, envs ddl-telecom and ddl-vllm, weights
bash telecom_boed/scripts/build_ddl_verl_pm.sh    # Perlmutter: env ddl-verl (patched verl 0.9.1); read its header first
bash telecom_boed/scripts/setup_local.sh          # local, CPU only: τ²-bench clone and env ddl-telecom
```

τ²-bench is pinned to commit `4ce7c03` and is never edited. Pinned package lists are in `constraints/`, the verl patch is in
`patches/verl/`. Start τ²-bench runs through `telecom_boed.tau2_ext.launch` (the launchers do this): it applies two
bug fixes at run time and refuses the held-out test split unless `--eval-final` is given.

## Running each stage

Most launchers print their plan without starting a job when run as `DRY_RUN=1 bash <launcher>`. Each header lists every option.
Run configs are in `configs/runs/`; a config that has been used is not edited, a new one is added.

**1. Teacher episodes** (one GPU; or a full node with 4 workers, one vLLM server per GPU)

```bash
sbatch -t 02:30:00 --export=ALL,RUN_TAG=teacher,CONFIGS="s1_teacher_train54x4",TAU2_TIMEOUT_S=2400 telecom_boed/slurm/tau2_launch_l2_v3.sbatch
sbatch --export=ALL,RUN_TAG=s6a,STEMS="s6a_teacher_t07x4" telecom_boed/slurm/tau2_launch_node_v1.sbatch
```

**2. SFT**

```bash
cd telecom_boed
python -m telecom_boed.learn.build_sft <run_dir>... --marginals label --out sft.jsonl --stats sft_stats.json
python -m telecom_boed.learn.mix_data sft.jsonl <more.jsonl>... --out mixed.jsonl --stats mix_stats.json
cd ..
sbatch --export=ALL,DATA=<mixed.jsonl>,TAG=<name> telecom_boed/slurm/sft_pm_v2.sbatch
```

**3. DAgger.** Run the student with the teacher as labeller, build the rows, then repeat stage 2 with them included.

```bash
sbatch --export=ALL,RUN_TAG=dagger,CONFIGS="s4_dagger_student_train54",VLLM_EXTRA_ARGS="--enable-lora --max-lora-rank 64 --lora-modules sft=<adapter>" \
  telecom_boed/slurm/tau2_launch_l2_v3.sbatch
python -m telecom_boed.learn.build_dagger <run_dir>... --out dagger.jsonl --stats dagger_stats.json   # from telecom_boed/
```

**4. GRPO** (start from an SFT adapter with dropout set to 0)

```bash
python telecom_boed/scripts/s5_prep_adapter.py <sft_adapter> <adapter_d0>

# 1 node: 1 step, 20 tasks x 8 episodes
sbatch --export=ALL,ADAPTER=<adapter_d0>,TAG=grpo1n,STEPS=1,BATCH=20,N=8 telecom_boed/slurm/grpo_pm_v14.sbatch

# 2 nodes: trainer node + rollout node; add S5_SYNC_DTYPE=fp8 for the FP8 push
sbatch -q regular -t 08:00:00 --export=ALL,ADAPTER=<adapter_d0>,TAG=grpo2n,STEPS=14,BATCH=20,N=8 telecom_boed/slurm/grpo_pm_split2n_v5.sbatch
```

`scripts/grpo_ckpt_extract_v1.sh` turns a verl checkpoint into a LoRA adapter. `scripts/s5_comm_report.py` writes the per-step
time and weight-push tables.

**5. Evaluation.** Serve the adapter with `VLLM_EXTRA_ARGS` as in stage 3 and use an evaluation config, for example
`s3_sft_guess_dev20`. From `telecom_boed/`:

```bash
python scripts/guess_eval_v2.py <run_dir>... --out-md eval.md
python -I scripts/telecom_status.py
```

## Tests

The tests run on CPU in the `ddl-telecom` environment and need the pinned τ²-bench clone. No GPU or model server is used.

```bash
cd telecom_boed
pip install -e . --no-deps
python -m pytest tests -q --ignore=tests/test_agent_loop_v4_empty.py --ignore=tests/test_sentinel_pad_v4.py --ignore=tests/test_tied_alias_v1.py
```

The three ignored files need PyTorch; run them in an environment that has it. One test is known to fail:
`test_first_user_message_intent_matches_task[l2ctrl_-8]`.

## Layout

| Path | Contents |
|---|---|
| `src/telecom_boed/` | Package: τ²-bench integration, agents, training and data code |
| `configs/` | Run, verl, persona and split configs |
| `slurm/`, `scripts/` | Launchers, setup, reports. Numbered versions (`_v1`, `_v2`, ...) are kept because runs refer to them |
| `shims/` | Start-up patches for vLLM inside verl, selected by the GRPO launchers |
| `constraints/`, `patches/` | Pinned environments and the verl patch |
| `tests/` | CPU tests |

Run outputs, logs, datasets and model weights are not in the repository.
