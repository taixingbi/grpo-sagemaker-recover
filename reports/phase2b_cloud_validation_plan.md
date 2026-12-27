# Phase 2B cloud validation plan

**Status: approved ($10) and partly run.** 4 of 9 cases are done; see the [results](phase2b_pilot_results.md). The plan below is unchanged.

## Purpose

The rules win in a simulator whose signals may be cleaner than reality. This pilot checks the ten failure types that were never compared with SageMaker, as far as that is possible at low cost. It can overturn the NO-GO recommendation. It cannot train or test an agent.

## Runs

Nine cases, 14 jobs, one at a time, on ml.g4dn.xlarge. Fixed in `configs/phase2b_pilot.json`.

| Case | Question | Jobs | Expected billed time | Expected cost | Worst case |
|---|---|---|---|---|---|
| P1 | What does SageMaker report when data workers use up host memory? Do fewer workers fix it? | 2 | 770 s | $0.16 | $1.10 |
| P2 | Does steady memory growth end the same way, and can one-minute metrics show it? | 2 | 850 s | $0.17 | $1.10 |
| P3 | What does a hang look like at the runtime limit? | 2 | 1,030 s | $0.21 | $0.77 |
| P4 | Does slow loading show as low GPU use? Do workers fix it? | 2 | 1,060 s | $0.22 | $0.77 |
| P5 | Does a very high learning rate give NaN in 16-bit? | 2 | 765 s | $0.16 | $1.10 |
| P6 | Is the message for an unusable record the same as locally? | 1 | 315 s | $0.06 | $0.55 |
| P7 | Healthy 800-step control for P8 | 1 | 700 s | $0.14 | $0.55 |
| P8 | How far do shuffled answers move the loss? | 1 | 700 s | $0.14 | $0.55 |
| P9 | Does batch 14 fit in GPU memory, as assumed? | 1 | 500 s | $0.10 | $0.55 |
| **Total** | | **14** | **6,690 s** | **$1.37** | **$7.07** |

Total time is about 2.5 hours, mostly waiting. Costs are explained in [phase2b_cost_estimation.md](phase2b_cost_estimation.md).

## How results will be used, decided in advance

For each case we compare failure status, exit code, message, metrics and loss with the simulator.

| Outcome | Decision |
|---|---|
| Evidence matches in at least 7 of 9 cases | The simulator is good enough; the NO-GO stands |
| It differs in 3 or more | Correct the simulator, build a **new** private set, and score the unchanged blind rules again |
| Blind rules then solve less than 80% of scenarios | Reopen the question of an agent |

One run per case shows what can happen. It does not give rates.

## Safeguards

- The controller refuses to start without `--approve-usd 10`, and that flag may be used only after approval.
- Worst cost is reserved before each job. Compute stops at $8.50.
- One job at a time. A restarted controller continues and does not submit twice.
- Failed or surprising runs are kept and reported.
- Names are neutral and fault settings stay out of Git.

## Clean-up

After each case, evidence is downloaded and that case's S3 files, including old versions, are deleted. Afterwards we check that no job is running and list what remains. CloudWatch logs stay.

## Not covered

- **Missing read permission:** needs an IAM change.
- **Slow compute:** cannot be caused honestly.
- **Missing or incompatible checkpoints:** decided by our script and PyTorch, and already reproduced locally.
- **Hardware, host and network failures, and multi-GPU training.**

The pilot does not need any Terraform or IAM change.
