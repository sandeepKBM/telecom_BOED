# Telecom BOED — Project Status

**Course:** Distributed Deep Learning, Rutgers University  
**Team:** Team One  
**Contributors:** Sandeep Senthil Kumar and Samarth Raj Sathish Kanth  
**Last updated:** December 3, 2026

## 1. Project Overview

This project develops a self-hosted AI telecom support agent using Qwen3-8B and the τ²-Bench telecom benchmark. The objective is to train an agent to diagnose hidden device faults, select appropriate troubleshooting actions, recover from unsuccessful actions, and resolve customer problems.

The final approach combines Bayesian planning, supervised fine-tuning (SFT), and Group Relative Policy Optimization (GRPO).

## 2. Development Milestones

| Milestone | Status |
|---|---|
| Benchmark environment setup | Completed |
| Self-hosted Qwen3-8B inference | Completed |
| Baseline agent evaluation | Completed |
| Bayesian fault tracking | Completed |
| Simulator-based rollout planning | Completed |
| Hidden-state probe experiments | Completed |
| Training data generation | Completed |
| LoRA supervised fine-tuning | Completed |
| GRPO reinforcement learning | Completed |
| Two-node distributed GRPO experiments | Completed |
| GPU utilization and compute accounting | Completed |
| Held-out model evaluation | Completed |
| Publication of final training scripts | Pending |
| Repository documentation improvements | In progress |

## 3. Project Evolution

### September 2026 — Initial Proposal

- Proposed a self-correcting telecom agent.
- Planned teacher-verified repair trajectories.
- Proposed a workflow controller for retrying, requesting information, and escalating.
- Identified distributed training and quality–cost evaluation as key objectives.

### November 2026 — Project Status Update

- Completed simulator integration and baseline evaluation.
- Replaced the frontier-model teacher approach with Bayesian planning.
- Developed a fault tracker covering 2,285 possible fault combinations.
- Demonstrated improved performance using simulator-based rollout planning.
- Conducted hidden-state probing and tool-call validation experiments.

### December 2026 — Final Project Results

- Completed LoRA supervised fine-tuning using 7,349 training examples.
- Completed distributed GRPO experiments.
- Separated training and rollout generation across two Perlmutter nodes.
- Evaluated model performance on 40 held-out tasks with four attempts per task.
- Recorded GPU utilization, training performance, and computational resource consumption.

## 4. Experimental Results

### Held-out Test Performance

| Model | Successful episodes | Pass rate | Valid tool calls |
|---|---:|---:|---:|
| Base Qwen3-8B | 0/160 | 0.0% | 24.8% |
| Bayesian Planner | 79/160 | 49.4% | 93.9% |
| LoRA SFT | 87/160 | 54.4% | 100% |
| GRPO Step 1 | 84/160 | 52.5% | 100% |

The SFT model achieved the highest observed held-out pass rate. Additional statistical analysis is needed to establish the significance of its improvement over the planner.

### Supervised Fine-Tuning

- Training examples: 7,349
- Supervised decision turns: 73,909
- LoRA rank: 64
- Learning rate: 1e-4
- Epochs: 2
- Training steps: 914
- Initial loss: 0.659
- Final loss: 0.025

### GRPO Reinforcement Learning

- Learning rate: 5e-6
- Rollouts: 20 tasks with eight attempts per task
- Reward: Simulator-verified task completion
- SFT development pass rate: 30%
- GRPO development pass rate at step 7: 45%

## 5. Distributed Computing Results

The final GRPO architecture separates model training and rollout generation across two compute nodes.

| Metric | Result |
|---|---:|
| Total project GPU-hours on Perlmutter | 233.88 |
| Total project node-hours | 58.47 |
| LoRA adapter transfer size | 698 MB |
| Mean rollout-node GPU utilization | 41.8% |
| Mean trainer-node GPU utilization | 12.6% |
| Peak training memory per GPU | 23.4 GB |

### GRPO Step-Time Comparison

| Configuration | Step time |
|---|---:|
| One node, A100 40 GB | 2,186 s |
| Two nodes, A100 40 GB | 2,274 s |
| Two nodes, A100 80 GB | 1,443 s |

The 80 GB configuration used a different batch configuration and should not be interpreted as a strictly matched scaling comparison.

Episode generation remains the primary performance bottleneck.

## 6. Known Limitations

- Rollout generation accounts for approximately 85% of GRPO step time.
- Trainer GPUs remain underutilized while waiting for rollouts.
- Agent performance depends on simulated customer behavior.
- SFT and GRPO results require additional statistical analysis.
- The GRPO development and held-out evaluations use different checkpoints.
- The current repository snapshot does not include the complete final SFT and GRPO implementation.

## 7. Planned Improvements

### Documentation and Reproducibility

- [ ] Update README with final project results.
- [ ] Publish final SFT and GRPO training scripts.
- [ ] Document installation and execution commands.
- [ ] Pin software dependencies.
- [ ] Remove hardcoded environment paths.

### Code Reliability

- [ ] Improve experiment resume validation.
- [ ] Prevent evaluation directory-name collisions.
- [ ] Validate cached benchmark data.
- [ ] Separate unit tests from integration tests.
- [ ] Add GitHub Actions for automated testing.

### Performance Optimization

- [ ] Improve concurrent rollout generation.
- [ ] Investigate asynchronous rollout and training execution.
- [ ] Optimize Bayesian planner cache management.
- [ ] Explore adaptive task sampling for GRPO.
- [ ] Improve GPU utilization.

### Evaluation

- [ ] Add task-level confidence intervals.
- [ ] Report results by telecom fault category.
- [ ] Evaluate recovery and false acceptance rates.
- [ ] Measure GPU-hours per successful episode.
- [ ] Conduct controlled distributed scaling experiments.

## 8. Overall Status

The core academic project is complete, including Bayesian planning, supervised fine-tuning, reinforcement learning, distributed execution, and experimental evaluation.

Repository documentation, code portability, automated testing, and publication of the final training implementation remain areas for improvement.

All reported numerical results are based on the Team One final project presentation dated December 3, 2026.
