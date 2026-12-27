# grpo-sagemaker-recover

Research toward an agent, post-trained with GRPO, that diagnoses and recovers failed LLM training jobs on AWS SageMaker.

**Status:** Phase 2B, complex failures. In a simulator corrected with real SageMaker evidence, rule-based recovery solves **all 20** new private scenarios, so **we recommend not training an agent on this benchmark** ([results](reports/phase2b_v2_results.md)). The SageMaker pilot is paused at 4 of 9 cases because AWS no longer accepts our access keys ([incident](reports/incident_2026-12-26_aws_access.md)). No recovery agent or GRPO training exists. See [ROADMAP.md](ROADMAP.md).

## Start here

| Topic | Read |
|---|---|
| Results so far | [Phase 2B, second round](reports/phase2b_v2_results.md), [Phase 2B summary](reports/phase2b_summary.md), [Phase 2A summary](reports/phase2a_summary.md), [Phase 1 summary](reports/phase1_summary.md), [Phase 0 summary](reports/phase0_summary.md) |
| Running it | [Runbook](docs/runbook.md): install, deploy, run, resume, clean up |
| Failure types | [From public data](reports/failure_taxonomy.md), [specific to SageMaker](reports/sagemaker_failure_taxonomy.md) |
| Design | [Infrastructure](reports/infrastructure_design.md), [workload](reports/training_workload_design.md), [checkpoints](reports/checkpoint_recovery_design.md) |
| Evidence and cost | [Validation results](reports/validation_results.md), [costs](reports/cost_estimation.md), [AWS readiness](reports/aws_readiness_audit.md), [deployment readiness](reports/phase1_deployment_readiness.md) |
| Fault injection | [Design](reports/phase2a_experiment_design.md), [faults](reports/phase2a_fault_injection_results.md), [recovery](reports/phase2a_recovery_results.md), [dataset audit](reports/phase2a_dataset_audit.md), [cost](reports/phase2a_cost_report.md) |
| Complex faults (2B) | [Failure types](reports/phase2b_failure_taxonomy.md), [scenarios](reports/phase2b_scenario_design.md), [environment](reports/phase2b_environment_design.md), [tools](reports/phase2b_tool_interface.md), [rule baselines](reports/phase2b_rule_baseline_audit.md), [dataset audit](reports/phase2b_dataset_audit.md), [cloud plan](reports/phase2b_cloud_validation_plan.md), [pilot](reports/phase2b_pilot_results.md), [simulator fidelity](reports/phase2b_v2_fidelity.md), [cost](reports/phase2b_cost_estimation.md) |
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
.venv-train/bin/python scripts/phase2b_v2_benchmark.py   # score the Phase 2B rules on the public scenarios
```

A SageMaker job costs about $0.09, and at most $0.55. Follow the [runbook](docs/runbook.md).

## Layout

| Path | Contents |
|---|---|
| `configs/` | Training configuration with every version pinned; Phase 2A and 2B settings |
| `training/` | Training script, checkpoint integrity, input preparation, job submission |
| `monitoring/` | Status, failure evidence, logs, metrics, artifact checks |
| `recovery_env/` | Phase 2B simulator, tools, public scenarios, rule baselines |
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
