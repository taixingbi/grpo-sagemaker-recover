# Phase 3: how far conventional methods get on public data

CPU only, on public data. Code: [scripts/phase3_localization.py](../scripts/phase3_localization.py), [scripts/phase3_bloom.py](../scripts/phase3_bloom.py), [scripts/phase3_repeat_faults.py](../scripts/phase3_repeat_faults.py). Results: [analysis/phase3/](../analysis/phase3/).

## Findings

1. **The ByteDance trace cannot show that any method localizes well.** Even a perfect reader of a job's alerts finds a faulty node in at most 32 of 98 jobs. In the other 66, no faulty node raised an alert.
2. **Simple rules stay far below that limit** (at most 6 of 98), and so does a learned ranking. This is a gap, but the labels are too poorly documented to say whether it can be closed.
3. **In the BLOOM log, rules find an error that can be a cause in 22 of 35 failure groups.** For the other 13, the log holds only communication errors, a crash without a reason, or nothing.
4. **A plain speed rule finds the one slow node episode of the BLOOM run, without a false alarm.** It says when, not where.
5. **B3 and the LLM agent of Phase 2C failed on different scenarios.** Each failed 3 of 62, with none in common.

## 1. Localization on the ByteDance alerts (task B)

98 jobs, a median of 632 nodes each, 144 faulty node labels. Score: the expected number of jobs with a faulty node in the top k, with ties resolved exactly. The list of methods was fixed before the first run. All are shown.

| Method | Top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Random | 0.3 | 1.5 | 2.9 |
| Most alerts | 3.0 | 4.2 | 5.2 |
| Most alert types | 4.6 | 6.5 | 8.1 |
| First alert | 0.0 | 3.6 | 5.3 |
| First alert that can be a cause | 0.0 | 3.9 | 6.0 |
| Last alert before the end | 0.0 | 6.1 | 8.3 |
| Alerts that are rare within the job | 4.0 | 8.3 | 10.4 |
| Silent node when most nodes alert | 3.6 | 5.0 | 6.3 |
| Decision tree of the above | 0.0 | 4.7 | 6.7 |
| Learned ranking, tested on unseen job groups | **6.0** | 7.2 | 9.7 |
| **Ceiling for any method that sees only the job's alerts** | **32.2** | 33.2 | 34.3 |

- **The ceiling** assumes a method that always picks the right node among those that alerted, and guesses among silent ones, because their records are identical. It applies to an LLM as well.
- **First-failure detection does not work here.** Early alerts are mostly chronic, such as weak optical signals.
- **Uncertainty is large.** The 98 jobs form only 32 groups that do not share half their nodes. The learned ranking reaches 6%, with a 95% interval of 2 to 12%.
- **A warning about leakage.** "Was this node labelled faulty in another job?" reaches 24 jobs at top 10, more than any method above. The order of the jobs is unknown, so this may use the future. Any published score on this trace should say how it treats repeated nodes.

## 2. First-failure analysis on the BLOOM log (tasks A and B)

The [public log](https://huggingface.co/bigscience/tr11-176B-logs) of the 176B run on 384 GPUs. We grouped failure reports less than 10 minutes apart. A rule then looks for an error that can be a cause, and treats communication errors as consequences.

| Class | Groups | On a single host |
|---|---|---|
| Software or configuration | 8 | 1 |
| GPU or driver | 7 | 6 |
| Checkpoint or layout mismatch | 3 | 0 |
| Storage | 2 | 1 |
| Data loader killed | 2 | 0 |
| **An error that can be a cause** | **22** | **8** |
| Communication symptom only | 7 | 6 |
| Process crash, no reason given | 4 | 1 |
| No error text | 2 | 0 |

- **This is coverage, not accuracy.** The log has no cause labels. We wrote the classes after seeing its errors, and moved one rule after the first run, so coverage elsewhere will be lower.
- **The human record does not fill the gap.** We compared the log with the project's [chronicles](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md). Only one failure group can be matched to an individually described incident by its time (a GPU crash on 2022-03-21). A general note says that a GPU fails about every week. The log therefore does **not** become a labelled dataset.
- **The hardest incidents leave no failure report.** Three hangs during evaluation cost about 35 hours in total. No error was raised. The team blamed two other causes before finding a deadlock in the data loader.

### Slow training

Rule: raise an alarm when the median speed of 100 steps falls 3% below that of the 500 steps before. On 48 nodes at full batch size it raises **one** alarm, at step 42,759. The chronicle reports a slow node at "around 42k". The engineers then found the node by excluding groups of nodes and restarting. The log has no timing per node, so a rule cannot find the node from this file. One event says nothing about error rates.

## 3. Will a repaired node fail again? (nearest public data to task C)

StepFun trace: 573 repairs with a full week of follow-up; 178 (31%) were followed by a new fault within 7 days.

| Rule: keep the node out if | Flagged | Correct | Repeats found |
|---|---|---|---|
| Always | 573 | 31% | 100% |
| It had any earlier fault | 344 | 34% | 66% |
| It had two or more earlier faults | 210 | 36% | 43% |
| Its last fault ended less than 7 days before | 175 | **44%** | 43% |
| Its last fault ended less than 30 days before | 243 | 39% | 53% |
| The repair took under 24 hours | 302 | 36% | 61% |
| The cause was recorded as unknown | 249 | 33% | 47% |

Recent faults help a little. The trace has no repair actions, no job impact and no costs, so it cannot show which decision was right.

## 4. Coverage of the methods in the brief

| Method | Tested here | Published evidence |
|---|---|---|
| Error classification | BLOOM: a possible cause in 22 of 35 groups | [NVIDIA Attribution](https://docs.nvidia.com/attribution/get-started/overview) does this with rules; no accuracy published |
| Temporal correlation, first failure | ByteDance: fails. BLOOM: useful | L4: earliest error finds the node in 47.3%, L4 itself in 65.8% |
| Dependency graph | Not testable, no public data with dependencies | Mycroft, Holmes, MGraph |
| Rank-level anomalies | Not testable, no public data per rank | Minder: precision 0.904, recall 0.883 |
| Statistical straggler detection | BLOOM: one event, found | Greyhound: 498 of 499 jobs correct |
| Elastic recovery policy | Not testable | ByteRobust, Unicron |
| Generic decision tree | ByteDance: no better than its parts | - |

Sources and page numbers are in the [literature audit](phase3_literature_audit.md).

## 5. Failure overlap in Phase 2C

| | Failed scenarios |
|---|---|
| B3 only | 3 |
| LLM agent only | 3 |
| Both | **0** |

At least one of the two solves all 62. This does **not** show that a combination would: someone must choose between them without knowing the answer, and six scenarios are too few to learn when to trust which. The six come from a set that is now used up. We changed nothing and did not rerun it.
