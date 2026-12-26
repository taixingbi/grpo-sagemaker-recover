# grpo-sagemaker-recover

Research toward an agent, post-trained with GRPO, that diagnoses and recovers failed LLM training jobs on AWS SageMaker.

**Status:** Phase 1 is complete. A small training job runs on SageMaker, and stopping and resuming it from a checkpoint works. There is no fault injection, recovery agent or GRPO training yet. See [ROADMAP.md](ROADMAP.md).

## Start here

| Topic | Read |
|---|---|
| Results so far | [Phase 1 summary](reports/phase1_summary.md), [Phase 0 summary](reports/phase0_summary.md) |
| Running it | [Runbook](docs/runbook.md): install, deploy, run, resume, clean up |
| Failure types | [From public data](reports/failure_taxonomy.md), [specific to SageMaker](reports/sagemaker_failure_taxonomy.md) |
| Design | [Infrastructure](reports/infrastructure_design.md), [workload](reports/training_workload_design.md), [checkpoints](reports/checkpoint_recovery_design.md) |
| Evidence and cost | [Validation results](reports/validation_results.md), [costs](reports/cost_estimation.md), [AWS readiness](reports/aws_readiness_audit.md), [deployment readiness](reports/phase1_deployment_readiness.md) |
| Datasets | [Audit](reports/dataset_audit.md), [analysis](reports/dataset_analysis.md) |
| Toward GRPO | [Feasibility](reports/grpo_feasibility.md), [environment notes](docs/grpo_environment.md), [fault mapping](reports/sagemaker_fault_mapping.md) |

## Quick check, no AWS account needed

```bash
python3.12 -m venv .venv       && .venv/bin/pip install -r requirements.txt
python3.12 -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt
scripts/run_all.sh                             # reproduce the Phase 0 analysis
.venv-train/bin/python scripts/sm.py prepare   # download the pinned model and data
scripts/check.sh                               # all tests and scans, CPU only
```

A SageMaker job costs about $0.09, and at most $0.37. Follow the [runbook](docs/runbook.md).

## Layout

| Path | Contents |
|---|---|
| `configs/` | The one training configuration, with every version pinned |
| `training/` | Training script, checkpoint integrity, input preparation, job submission |
| `monitoring/` | Status, failure evidence, logs, metrics, artifact checks |
| `scripts/` | Command line (`sm.py`), all checks (`check.sh`), Phase 0 analysis |
| `terraform/` | AWS infrastructure |
| `containers/` | Why no custom image is used |
| `datasets/`, `analysis/` | Data manifest; generated tables and charts |
| `experiments/` | Collected job records; ignored by Git |
| `reports/`, `docs/`, `tests/` | Reports, runbook and notes, tests |

## Data credits

- [llm-training-alert-trace](https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace), CC BY 4.0. Ding et al., *Reflex: Event-Driven Automated Fault Localization for Large-Scale LLM Training*, FSE Companion '26.
- [InfiniteHBD-Trace](https://github.com/stepfun-ai/InfiniteHBD-Trace), Apache-2.0. Shou et al., *InfiniteHBD*, SIGCOMM 2025.
# grpo-sagemaker-recover
- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), Apache-2.0, Hugging Face.
- [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC BY-SA 3.0, Databricks.
