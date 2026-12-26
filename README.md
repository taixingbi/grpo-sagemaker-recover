# grpo-sagemaker-recovery

Research toward an agent, post-trained with GRPO, that diagnoses and recovers failed LLM training jobs on AWS SageMaker.

**Status:** Phase 0 (public data analysis and failure taxonomy) is complete. There is no agent, infrastructure or trained model yet. See [ROADMAP.md](ROADMAP.md).

## Start here

[reports/phase0_summary.md](reports/phase0_summary.md) has the findings, limitations and recommendations. Details:

- [Dataset audit](reports/dataset_audit.md): source, license, schema, gaps
- [Dataset analysis](reports/dataset_analysis.md): statistics and charts
- [Failure taxonomy](reports/failure_taxonomy.md): categories and strength of evidence
- [SageMaker fault mapping](reports/sagemaker_fault_mapping.md): what can be reproduced, and cost
- [GRPO feasibility](reports/grpo_feasibility.md): state, actions, reward, constraints

## Reproduce

Needs Python 3.12, about 50 MB of disk, and network access for the first download. CPU only.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/run_all.sh
```

This downloads both datasets at pinned revisions, verifies checksums, regenerates `analysis/` and runs the tests.

## Layout

| Path | Contents |
|---|---|
| `datasets/manifest.json` | Source, license, revision and SHA-256 of every raw file |
| `datasets/raw/` | Downloaded data; ignored by Git |
| `scripts/` | Download and analysis code |
| `analysis/` | Generated tables and charts, plus the hand-written `category_mapping.csv` |
| `reports/` | Phase 0 reports |
| `tests/` | Data integrity and method checks |

## Data credits

- [llm-training-alert-trace](https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace), CC BY 4.0. Ding et al., *Reflex: Event-Driven Automated Fault Localization for Large-Scale LLM Training*, FSE Companion '26.
- [InfiniteHBD-Trace](https://github.com/stepfun-ai/InfiniteHBD-Trace), Apache-2.0. Shou et al., *InfiniteHBD*, SIGCOMM 2025.
# grpo-sagemaker-recover
