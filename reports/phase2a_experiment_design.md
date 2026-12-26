# Phase 2A experiment design

Written before any Phase 2A job ran. Changes made after the pilot are listed at the end.

## Question

For five common training failures on SageMaker: what evidence does each leave, and does a predefined action really recover the run?

This is a measurement of faults and known fixes. No agent makes decisions.

## Scenarios

| ID | True cause | How it is produced | Predefined recovery |
|---|---|---|---|
| C00 | None | Normal run | None |
| F01 | Batch too large for GPU memory | Batch size 32 instead of 8 | Restore batch size, start again |
| F02 | Training process killed | SIGKILL from the parent process, 5 to 25 seconds after checkpoint 50 | Resume from the last valid checkpoint |
| F03 | Damaged checkpoint | 64 KiB of the weights inverted in S3; file size unchanged | Remove the damaged version so S3 serves the previous one, then resume |
| F04 | Wrong S3 path | Training channel points to an empty prefix | Correct the path, submit again |
| F05 | Runtime limit too short | 360 seconds instead of 1,800 | Restore the limit, resume |

All are genuine software, data or configuration faults. **None is a hardware fault, and none imitates one.**

F02 differs from the Phase 1 stop: SIGKILL cannot be caught, so the script gets no chance to save.

F03 starts from checkpoint 150 of the control with the same repetition number. The failing job therefore represents a run that had already reached step 150.

## Episodes

Five repetitions of six scenarios: 30 episodes, at most 55 jobs, one at a time. The first six are pilots, one per scenario. The rest run only after the pilots' labels are checked. Their order is shuffled with a fixed seed, except that each control precedes the F03 episode that depends on it.

Repetitions share the data, seed and configuration. **They measure the variability of the platform, not of models or datasets.** Five repetitions cannot support claims about rare behavior.

## Keeping labels away from agents

- Jobs, tags and paths carry random IDs only.
- Every job uses the same entry point. In F02, one code file differs; code is not part of the observations, and every job has its own code path.
- Observations, labels and outcomes are separate files. The export stops if an observation contains words such as "fault" or "inject".
- Observations cover the first attempt only. The recovery would reveal the answer.

The labels are public in this repository. A model trained on public code could have seen them, so this set suits development, not a final blind test.

## Measures

| Measure | Definition |
|---|---|
| Injection valid | The first attempt shows the required evidence, for example exit code 137 for F02. Judged from evidence, not intent |
| Recovered | All of: job completed, 200 steps, every model hash matches, resumed from the expected checkpoint, eval loss within 0.005 of the control mean |
| Platform start-up | Job creation to the start of the `Training` stage |
| Execution latency | Start of `Training` to the first logged step beyond the pre-failure progress |
| Steps repeated | Last logged step before failure minus the resume step |
| Excess GPU time | Billed seconds of the whole episode minus the control mean |

Progress is logged every 10 steps, so step-based measures have that resolution. The 0.005 tolerance was fixed in advance; Phase 1 runs differed by 0.0001.

## Rules

- A failed injection or recovery is kept and reported. Nothing is replaced.
- If the pilot shows that an injection does not work, it may be corrected once. The failed pilot stays in the record.

## Budget

| | |
|---|---|
| Budget | $10, of which $8.50 for compute and $1.50 reserved for storage, requests and transfer |
| Expected compute | about $4 |
| Per job | at most 30 minutes and $0.37 (corrected after the pilot, see below) |

Before each launch the controller reserves the job's worst case and refuses if the total could pass the limit. Reservations become actual cost when a job ends. S3 objects of finished episodes are deleted, after hashes and metrics are recorded.

## Changes after the pilot

The six pilots ran on 2026-12-26. Five injections worked. These changes apply to the other 24 episodes.

| Change | Reason |
|---|---|
| F05 limit is 80 seconds, was 360 | The pilot (`69d29c5870`) completed normally: billed for 455 seconds under a 360-second limit. At the time this was read as the limit covering only the `Training` stage, about 136 seconds, and not the download. Checkpoint 50 is saved about 41 seconds into that stage and the run ends at about 127, so 80 interrupts it midway. The pilot stays in the dataset as a failed injection, so F05 has at most four valid episodes. **This correction also failed, see below** |
| Each reservation includes 900 seconds more, and a job passing its reserved time is stopped | The pilot was billed for longer than its limit, so the old per-job maximum of $0.37 was too low. The maximum is now $0.55. The $10 budget and $8.50 compute limit are unchanged |
| Final models are checked while the next job runs | Each check downloads 500 MB and took 3 to 5 minutes. The checks themselves are unchanged |

The labels, recovery actions, measures and tolerance are unchanged.

### The F05 correction did not work

Episode `3b302bebdd` ran with the 80-second limit and also completed. Its `Training` stage lasted 130 seconds and it was billed for 431. So the limit is not enforced promptly even within that stage, and the explanation above is incomplete. AWS documentation says a job is ended when it reaches the limit but not how soon.

F05 has used its one correction. Its other three episodes were put on hold and the remaining scenarios continued without them.

### Second F05 correction

This departs from the one-correction rule above. The project owner approved it on 2026-12-26, and it was written down before it ran.

- **Change:** the three held F05 episodes train for 800 steps instead of 200, in both attempts, with a limit of 180 seconds in the first. The recovery restores 1,800 seconds and resumes. Training is expected to need about 7 minutes, so the limit has several minutes to act.
- **Stop rule:** one episode runs first. If the limit does not stop it, the other two do not run.
- **Record:** both earlier attempts stay in the dataset as failed injections. F05 can have at most three valid episodes.
- **Weaker check:** no control has 800 steps, so eval loss and excess GPU time are not compared for these episodes. Completion, step count, model hashes and the resume point still are.
- **Shortcut in the data:** `max_steps` is 800 only in these episodes, so it gives the label away. They must not be used to test whether an agent can recognise a timeout.

**Outcome:** the first episode was stopped by the limit, so the other two ran. All three injections worked. See [results](phase2a_fault_injection_results.md).
