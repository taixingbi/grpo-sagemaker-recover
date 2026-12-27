# grpo-sagemaker-recover

Research toward an agent, post-trained with GRPO, that diagnoses and recovers failed LLM training jobs on AWS SageMaker.

**Status:** Phase 3 complete: a study of failures in distributed training, from literature and public data. Result: **conditional go for one small evaluation of diagnosis, no-go for building or training an agent** ([decision](reports/phase3_research_decision.md)). Before that, in the Phase 2C simulator, a frontier LLM agent and strong generic rules each solve **59 of 62** new private scenarios, so there is **no reason yet to train an agent** ([summary](reports/phase2c_summary.md)). Nothing in Phase 2C was measured on SageMaker: the AWS account is suspended and the pilot is paused at 4 of 9 cases ([incident](reports/incident_2026-12-26_aws_access.md)). No SFT or GRPO training exists. See [ROADMAP.md](ROADMAP.md).

## Start here

| Topic | Read |
|---|---|
| Results so far | [Phase 3 feasibility](reports/phase3_distributed_training_feasibility.md), [Phase 2C summary](reports/phase2c_summary.md), [Phase 2B, second round](reports/phase2b_v2_results.md), [Phase 2B summary](reports/phase2b_summary.md), [Phase 2A summary](reports/phase2a_summary.md), [Phase 1 summary](reports/phase1_summary.md), [Phase 0 summary](reports/phase0_summary.md) |
| Running it | [Runbook](docs/runbook.md): install, deploy, run, resume, clean up |
| Failure types | [From public data](reports/failure_taxonomy.md), [specific to SageMaker](reports/sagemaker_failure_taxonomy.md) |
| Design | [Infrastructure](reports/infrastructure_design.md), [workload](reports/training_workload_design.md), [checkpoints](reports/checkpoint_recovery_design.md) |
| Evidence and cost | [Validation results](reports/validation_results.md), [costs](reports/cost_estimation.md), [AWS readiness](reports/aws_readiness_audit.md), [deployment readiness](reports/phase1_deployment_readiness.md) |
| Fault injection | [Design](reports/phase2a_experiment_design.md), [faults](reports/phase2a_fault_injection_results.md), [recovery](reports/phase2a_recovery_results.md), [dataset audit](reports/phase2a_dataset_audit.md), [cost](reports/phase2a_cost_report.md) |
| Complex faults (2B) | [Failure types](reports/phase2b_failure_taxonomy.md), [scenarios](reports/phase2b_scenario_design.md), [environment](reports/phase2b_environment_design.md), [tools](reports/phase2b_tool_interface.md), [rule baselines](reports/phase2b_rule_baseline_audit.md), [dataset audit](reports/phase2b_dataset_audit.md), [cloud plan](reports/phase2b_cloud_validation_plan.md), [pilot](reports/phase2b_pilot_results.md), [simulator fidelity](reports/phase2b_v2_fidelity.md), [cost](reports/phase2b_cost_estimation.md) |
| Generalization and LLM agent (2C) | [Design](reports/phase2c_generalization_design.md), [dataset audit](reports/phase2c_dataset_audit.md), [simulator validation](reports/phase2c_simulator_validation.md), [rules](reports/phase2c_rule_baseline_results.md), [agent](reports/phase2c_frontier_agent_results.md), [failures](reports/phase2c_failure_analysis.md), [decision](reports/phase2c_research_decision.md), [scenario format](docs/scenario_format_2c.md) |
| Distributed training (3) | [Literature](reports/phase3_literature_audit.md), [datasets](reports/phase3_public_dataset_audit.md), [failure types](reports/phase3_failure_taxonomy.md), [existing automation](reports/phase3_existing_automation_analysis.md), [baselines](reports/phase3_baseline_feasibility.md), [roadmap](reports/phase3_experimental_roadmap.md), [decision](reports/phase3_research_decision.md) |
| AWS incidents | [Access keys rejected](reports/incident_2026-12-26_aws_access.md), [jobs refused](reports/aws_job_rejections_2026-12-26.md) |
| Decisions | [Decision log](docs/decisions.md) |
| Datasets | [Audit](reports/dataset_audit.md), [analysis](reports/dataset_analysis.md) |
| Toward GRPO | [Feasibility](reports/grpo_feasibility.md), [environment notes](docs/grpo_environment.md), [fault mapping](reports/sagemaker_fault_mapping.md) |

## Quick check, no AWS account needed

```bash
python3.12 -m venv .venv       && .venv/bin/pip install -r requirements.txt
python3.12 -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt
scripts/run_all.sh                             # reproduce the Phase 0 analysis
.venv-train/bin/python scripts/sm.py prepare   # download the pinned model and data
scripts/check.sh                               # all tests and scans, CPU only
.venv-train/bin/python scripts/phase2c_benchmark.py --dev   # score all methods on the public Phase 2C scenarios
```

A SageMaker job costs about $0.09, and at most $0.55. Follow the [runbook](docs/runbook.md).

## Layout

| Path | Contents |
|---|---|
| `configs/` | Training configuration with every version pinned; Phase 2A and 2B settings |
| `training/` | Training script, checkpoint integrity, input preparation, job submission |
| `monitoring/` | Status, failure evidence, logs, metrics, artifact checks |
| `recovery_env/` | Simulator (v1 to v3), tools, public scenarios, rule baselines, LLM agent interface |
| `injection/` | Phase 2A faults and Phase 2B pilot, spending ledger, episode runner, records |
| `scripts/` | Command line (`sm.py`, `phase2a.py`), all checks (`check.sh`), Phase 0 analysis |
| `terraform/` | AWS infrastructure |
| `containers/` | Why no custom image is used |
| `datasets/`, `analysis/` | Data manifest and the Phase 2A and 2B datasets; generated tables and charts |
| `experiments/` | Collected job records; ignored by Git |
| `reports/`, `docs/`, `tests/` | Reports, runbook and notes, tests |

## Data credits

- [llm-training-alert-trace](https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace), CC BY 4.0. Ding et al., *Reflex: Event-Driven Automated Fault Localization for Large-Scale LLM Training*, FSE Companion '26.
- [InfiniteHBD-Trace](https://github.com/stepfun-ai/InfiniteHBD-Trace), Apache-2.0. Shou et al., *InfiniteHBD*, SIGCOMM 2025.
- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), Apache-2.0, Hugging Face.
- [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC BY-SA 3.0, Databricks.
