# Dataset analysis

The datasets are analyzed separately and never joined. Numbers come from `analysis/bytedance/` and `analysis/stepfun/`; regenerate with `scripts/run_all.sh`.

## 1. ByteDance: alerts during 98 training jobs

### Jobs

| | Median | Mean | Min | Max |
|---|---|---|---|---|
| Duration (h) | 11.1 | 15.6 | 0.4 | 144.1 |
| Nodes | 631.5 | 740.2 | 64 | 1,792 |
| Faulty nodes | 1 | 1.47 | 1 | 6 |
| Share of nodes that alerted | 8.5% | 23.1% | 0.3% | 100% |
| Unique alerts | 192.5 | 706.3 | 10 | 14,721 |

Finding a faulty node is a needle-in-a-haystack problem: 144 of 72,540 job-node labels (0.2%) are faulty.

### Alert patterns

![Most widespread alerts](../analysis/bytedance/alert_types_by_jobs.png)

- Raw volume misleads. `waiting_barrier` is 58% of all rows but occurs in 3 jobs, and three jobs produce 59% of all rows. We therefore count jobs and job-node pairs, which duplicates cannot inflate.
- The most widespread alerts are physical-layer: poor RDMA signal (55 jobs), GPU row-remap states (50 and 46 jobs) and RDMA link flaps (36 and 31 jobs).

![Jobs per category](../analysis/bytedance/categories_by_jobs.png)

The categories are ours (`analysis/category_mapping.csv`), inferred from alert names. They are not dataset labels.

- **Network:** 75 jobs. **GPU hardware:** 56. **Distributed communication:** 55.
- Distributed-communication alerts reach far more nodes (9,529 job-node pairs) than network alerts (2,839) or GPU-hardware alerts (466). That fits one fault stalling many peers, but the data cannot prove that direction.

### Do alerts identify the faulty node?

**Mostly not.** 108 of 144 faulty nodes (75%) raised no alert at all. In 66 of 98 jobs, no faulty node alerted.

Pooled over jobs, faulty and normal nodes alert equally often (25.0% and 25.5%; Fisher p = 1.0). That comparison is confounded by alert storms in a few jobs, so we also compare nodes within each job:

| Alert category | Faulty nodes observed | Expected by chance | Ratio | p (one-sided) | BH q |
|---|---|---|---|---|---|
| Any alert | 36 | 27.6 | 1.3 | 0.013 | - |
| Software process | 9 | 3.7 | 2.4 | 0.0002 | 0.002 |
| GPU hardware | 5 | 0.9 | 5.5 | 0.002 | 0.011 |
| Unclassified | 9 | 4.8 | 1.9 | 0.007 | 0.023 |
| Network | 8 | 4.8 | 1.7 | 0.10 | 0.26 |
| Distributed communication | 12 | 12.2 | 1.0 | 0.63 | 1.0 |

- GPU-hardware and software-process alerts point weakly toward the faulty node. Communication alerts do not: they show that something is wrong, not where.
- The first four results persist after dropping jobs with overlapping node sets (`enrichment_robustness.csv`), so near-duplicate jobs do not explain them.
- The counts are small. Five faulty nodes carry the GPU-hardware result. Treat it as a lead, not an effect size.

Simple rankings localize poorly. Choosing the node with the most distinct alert types finds a faulty node in 4 of 98 jobs, against 0.3 expected at random; the top 10 finds 7, against 2.9. **Any method that can only pick a node that itself alerted is capped at 32 of 98 jobs.**

### Data quality

No missing values, no alerts outside the job window, and Parquet row counts match the JSONL. The median gap between the last alert and job end is 14 minutes (maximum 14 hours). `end_time` is not documented as a failure time, so detection latency cannot be computed.

## 2. StepFun: 584 node faults over 345 days

![Faults by class](../analysis/stepfun/faults_by_class.png)

### Fault mix and downtime

| Our category | Faults | Share | Median downtime (h) | Mean (h) | p90 (h) |
|---|---|---|---|---|---|
| GPU hardware | 158 | 27.1% | 16.8 | 155.4 | 430.8 |
| Unclassified | 156 | 26.7% | 16.3 | 108.4 | 222.5 |
| Stress-test failure | 97 | 16.6% | 14.4 | 34.4 | 60.3 |
| Network (cable, NIC) | 70 | 12.0% | 37.4 | 178.2 | 539.1 |
| Power and cooling | 59 | 10.1% | 88.4 | 315.1 | 1,298.6 |
| Operational action | 20 | 3.4% | 16.5 | 36.1 | 96.2 |
| Host hardware | 10 | 1.7% | 25.6 | 58.5 | 152.7 |
| Host OS and tools | 10 | 1.7% | 15.1 | 32.4 | 48.1 |
| Storage | 4 | 0.7% | 12.8 | 18.5 | 39.6 |

- By the dataset's own levels: hardware 51.0%, software 4.1%, other 44.9%.
- The largest specific GPU cause is double-bit ECC errors above threshold (60). The largest network cause is link down (40).
- Downtime is heavy-tailed: overall median 20.4 h, mean 132.8 h. It measures time until the node returned, which may include waiting for parts or staff. It is not training recovery time.

### Fault rate

![Share of nodes down](../analysis/stepfun/fault_ratio.png)

- One fault per node every 236 days on average. If faults were independent, a 100-node job would meet one about every 2.4 days. This is an extrapolation, and the next two points show independence is doubtful.
- The rate is not steady: about days 60 to 118 had an elevated share of nodes down, peaking near 9%.
- Faults repeat. 135 of 231 affected nodes failed more than once. Of the 353 repeat faults, 182 (52%) began within 7 days of the previous repair, 101 of them in the same class. Returning a repaired node to service is itself a risk.
- 85 faults share an exact start time with another, up to 8 at once, which suggests batch detection or shared causes.

### Data quality

No missing values or duplicates, and every start has a matching end.

## 3. What the two datasets say together

This compares findings qualitatively; the units differ and the counts must not be combined.

- GPU hardware and network problems are prominent in both.
- Power and cooling appear only in StepFun; process crashes, NaN loss and communication stalls appear only in ByteDance. This probably reflects what each system records.
- Unknown causes are common in both: 43.5% of StepFun faults, and all 144 ByteDance faulty nodes.
- Neither shows out-of-memory errors, checkpoint failures or misconfiguration. That is absence of evidence, not evidence that they are rare.
