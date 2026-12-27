# Phase 3: public datasets

Checked 2026-12-27. No login, no gated terms. "Our count" means that we counted; other numbers are from the source.

## Verdict

| Task | Can public data evaluate it? |
|---|---|
| **A. Diagnosis** | **Partly.** Tens of real incidents written down by engineers. Good for a small test, too few for training |
| **B. Localization** | **Weakly.** One larger trace with poorly documented labels, and about 29 logbook incidents that name a node |
| **C. Recovery** | **No.** No dataset of real incidents that we found records what another action would have done. Only simulators grade actions |

We found no public collection of NCCL flight recorder dumps, and no RDMA telemetry with labelled training faults.

## Best candidates

| Dataset | License | Real incidents | Observations | Labels and who made them | A | B | C |
|---|---|---|---|---|---|---|---|
| [OPT-175B logbook](https://github.com/facebookresearch/metaseq/tree/main/projects/OPT/chronicles) | MIT (repository) | 46 operational (our count) | Notes with pasted errors, 992 GPUs | On-call engineers. Cause in 29, node in 29, action in 46; all three in 21 | Small | Small | Describes only |
| [BLOOM and BigScience 13B](https://github.com/bigscience-workshop/bigscience/tree/master/train), [M4](https://github.com/huggingface/m4-logs), [GLM-130B](https://github.com/zai-org/GLM-130B/blob/main/logs/main-log-en.md) | Unclear; Apache-2.0; Apache-2.0 | 46 (our count), many of them unstable losses | Notes, some stack traces | Engineers | Small | Weak | Describes only |
| [BLOOM raw log](https://huggingface.co/bigscience/tr11-176B-logs) | None stated | 35 failure groups (our count) | Errors with host, rank and time | **None**; 1 group matches a described incident | Coverage only | Weak | No |
| [Distributed training bug study](https://figshare.com/articles/dataset/Bugs_in_Modern_Distributed_Deep_Learning_Systems/30104959) | None stated | 849 GitHub issues, 485 on distributed training with known cause and fix (our count) | Issue text | Authors of the study | Software only | No | Type of fix only |
| [GC-Bench](https://huggingface.co/datasets/vessl/GpuClusterBench) | Apache-2.0, not for training | **0, simulated**: 71 families, 284 branches | Simulated commands and metrics | Rule table by its authors | Simulated | Simulated | Simulated |
| [ByteDance alert trace](https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace) | CC BY 4.0 | 98 jobs in 32 groups that do not share half their nodes | Alerts per node | "Ground truth", method not documented | No | Weak | No |
| [StepFun InfiniteHBD](https://github.com/stepfun-ai/InfiniteHBD-Trace) | Apache-2.0 | 584 node faults | Fault class, start, end | Method not documented | Weak | No | No |

### Completeness, environment and leakage

| Dataset | Time coverage | Environment | Risk of leaking the answer |
|---|---|---|---|
| OPT-175B | Nov 2021 to Jan 2022, continuous notes | 124 nodes of 8 GPUs, Slurm, cloud | **High.** Symptom, cause and action share one text. Probably in the training data of LLMs |
| BLOOM raw log | Mar to Jul 2022, whole run | 48 nodes of 8 GPUs, Slurm, DeepSpeed | Low for the log. The chronicles are well known |
| Bug study | Issue threads | DeepSpeed, Megatron-LM, Colossal-AI | High: threads contain the fix |
| GC-Bench | Simulated | Simulated GPU cluster | Controlled by its authors |
| ByteDance | Whole jobs, times shifted per job | 95 jobs on Hopper, 3 on Ampere GPUs | Nodes recur across jobs, see [baselines](phase3_baseline_feasibility.md) |
| StepFun | 345 days | 400 nodes of 8 GPUs | None seen |

## What changed for the two known datasets

- **Neither was updated.** We still could not read the Reflex paper (ACM refuses automated access).
- **ByteDance labels.** A search extract says that engineers verified faulty nodes with standard protocols. A second search did not confirm it. **Treat this as unverified.** Reading [the paper](https://doi.org/10.1145/3803437.3805245) in a browser would settle it.
- **New limit.** Even a perfect method finds a faulty node in only about a third of the jobs from alerts alone.

## What the logbooks can and cannot support

- **They can** test whether a method names the cause that engineers later wrote down.
- **They cannot** test recovery. They record one action. That the run "continued afterwards" is mostly inferred.
- **Many hardware cases follow one rule:** check every node, replace the bad one. A strong rule should do well.
- **The hard cases are few**, at most in the teens: silent hangs, first diagnoses that were wrong, damaged checkpoints, failures of the recovery tools.
- **Counts are approximate.** One reader, one pass, and that reader was a language model. A person must check them before use.

## Others checked and not chosen

| Dataset | Why not |
|---|---|
| [GF-Bench](https://github.com/cuiboyuan/nccl_log_rca_bench) | Logs per rank, but only 8 runs published; rank 0 is faulty in all four fault runs |
| [GPUAlert](https://github.com/Parv-01/gpualert-eval) | Simple rules already reach 0.997 macro-F1 |
| [GWDG telemetry](https://doi.org/10.5281/zenodo.19052367) | 16 incidents with telemetry, one dominant fault, no training jobs |
| [RFT-FaultBench](https://zenodo.org/records/23612747) | Injected algorithm faults, not infrastructure. Metadata read only |
| [AcmeTrace](https://github.com/InternLM/AcmeTrace), [Helios](https://github.com/S-Lab-System-Group/HeliosData), [Philly](https://github.com/msr-fiddle/philly-traces), [Alibaba](https://github.com/alibaba/clusterdata) | Job states without causes |
| [Delta GPU errors](https://doi.org/10.5281/zenodo.15287639), [Summit](https://doi.org/10.13139/OLCF/1970187), [Titan](https://github.com/olcf/TitanGPULife) | GPU errors without training symptoms. Delta and Summit files not opened |

**Not verified:** MIT Supercloud, Blue Waters, the K2-65B incident logs, one figshare set that blocks automated access. Kaggle, IEEE DataPort and OSF were covered by web search only.

No recovery trajectory was invented for any real incident.
