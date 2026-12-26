# Dataset audit

Checked 2026-12-25. Revisions and SHA-256 hashes for every file are pinned in `datasets/manifest.json`; `scripts/download_data.py` refuses files that do not match.

## Verdict

| | ByteDance alert trace | StepFun InfiniteHBD-Trace |
|---|---|---|
| Available | Yes, ungated | Yes |
| License | CC BY 4.0 | Apache-2.0 |
| Research use | Permitted with attribution | Permitted; keep license and notices |
| Revision | `89f843a7` (2026-09-03) | `7aacdc8c` (2025-05-21) |
| Paper | Reflex, FSE Companion '26, [10.1145/3803437.3805245](https://doi.org/10.1145/3803437.3805245) | InfiniteHBD, SIGCOMM 2025, [arXiv 2502.03885](https://arxiv.org/abs/2502.03885) |
| Unit of observation | Alert on a node during a training job | Node fault interval |
| Size | 98 jobs, 72,540 job-node labels, 344,175 alert rows | 584 faults on 231 of 400 nodes |
| Main label | Node is `normal` or `faulty` | Level / Class / Description of the fault |
| Suitable for | Alert patterns, fault localization | Fault mix, downtime, fault rate |
| Not suitable for | Root cause, failure rate, recovery | Training impact, symptoms, recovery actions |

Both are suitable for Phase 0, so no replacement was needed.

## ByteDance llm-training-alert-trace

**Authenticity.** Hosted by the `bytedance-research` organization on Hugging Face. The organization does not carry Hugging Face's verified flag. The cited DOI resolves, Crossref metadata matches the authors on the dataset card, and the paper's abstract says the authors open-source an anonymized alert dataset. We could not confirm that the paper links to this exact URL.

**Paper access.** ACM returned HTTP 403 for the full text; only the abstract and metadata were read. **How nodes were labelled `faulty`, and what each alert means, is therefore unverified.** The paper is CC BY, so reading it through a browser is the most useful follow-up.

| Field | Notes |
|---|---|
| `job_id`, `start_time`, `end_time` | Times are shifted by a random offset per job. Intervals within a job are preserved; order across jobs is lost. |
| `gpu_generation` | 95 Hopper, 3 Ampere |
| `ip_status` | Node to `normal` or `faulty`; described as ground truth |
| events: `ip`, `event_time`, `event` | 73 alert types, one-second resolution |

**Missing:** root cause, job outcome, reason for the job ending, alert severity, alert definitions, recovery action, recovery time, model or framework configuration, logs and metrics.

**Limitations**

- Every job has at least one faulty node, so there are no healthy control jobs. Failure rates cannot be estimated.
- The abstract describes 2,943 failures; 98 jobs are released. How they were selected is not documented on the card.
- Jobs are not independent. Of 4,753 job pairs, 93 share at least 90% of their nodes (Jaccard) and may be restarts of the same workload.
- 79.9% of event rows are exact duplicates. They could be several ranks on one host alerting in the same second, or a logging artifact. The documentation does not say.

## StepFun InfiniteHBD-Trace

**Authenticity.** Hosted by the `stepfun-ai` GitHub organization. The paper itself links to this repository.

| Field | Notes |
|---|---|
| `node_id` | Anonymized UUID |
| `event_time` | Days, relative |
| `event_type` | `fault_start` (node unavailable) or `fault_end` (node returned) |
| `fault_type` | `Level`, `Class`, `Desc` |

**Missing:** affected jobs, symptoms, alerts, GPU index, repair action, and how labels were assigned.

**Limitations**

- These are *node* faults in a pretraining cluster. Nothing says which ones interrupted a training job.
- 43.5% of faults are described only as "Unknown Error".
- All 584 faults have an end. Faults still open at the end of the trace were either absent or removed.
- The README says time is relative to the first event, yet the first event is at day 3.8955.
- Fourteen faults have zero duration.
- The README says the 400 servers were randomly picked; the paper variously describes a "3K-GPU" cluster and "3,200 GPUs" (400 nodes of 8).

**Cross-check.** Our counts equal the published `fault_statistics.json` exactly. Our time-weighted mean share of nodes down is 2.34% (paper: 2.33%). Our p99 is 7.75% (paper: 7.22%); the paper does not describe its calculation closely enough to explain the gap.

## Alternative considered

[AcmeTrace](https://github.com/InternLM/AcmeTrace) (Shanghai AI Lab, NSDI '24, CC BY 4.0) has 880,740 jobs with states such as `FAILED`, `CANCELLED` and `NODE_FAIL`. It has job outcomes, which neither dataset above provides, but no causes. It was not downloaded or analyzed. It is the best candidate if job-level failure rates are needed later.

## Follow-up, 2026-12-25: ByteDance labels still unverified

We searched again for a public copy of the Reflex paper. Only the ACM version was found, and it refuses automated access (HTTP 403). We found no preprint. These questions stay open:

1. Who or what assigned `faulty`: operators, automated tests, or Reflex itself? If Reflex assigned it, evaluating a method against the label partly measures agreement with Reflex.
2. Does `faulty` mean the node caused the failure, or only that it was replaced?
3. How were 98 of the 2,943 failures chosen?
4. Why did 75% of faulty nodes raise no alert?

Until they are answered, treat `faulty` as *the source's designation*, not as confirmed ground truth. The Phase 0 statistics are unchanged. The paper is open access (CC BY), so reading it in a browser should settle most of this.
