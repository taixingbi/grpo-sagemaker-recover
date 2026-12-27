# Phase 2B scenario design

30 scenarios, five random seeds each. 18 are public with their answers. 12 are private and used only for evaluation. A seed changes timing and size, not the problem, so the sample size for any claim is **scenarios, not episodes**.

## Families

| Family | What makes it hard | Public | Private |
|---|---|---|---|
| Single | One cause with a clear message | 2 | 1 |
| A. Ambiguous | The same message has several possible causes | 5 | 2 |
| B. Compound | One fault hides another | 2 | 2 |
| C. Failed first recovery | The obvious fix does not work | 2 | 3 |
| D. Silent | No error message | 3 | 2 |
| E. Benign | Looks wrong, is healthy | 4 | 2 |

## Public scenarios

All start from the same project: SmolLM2-135M, batch 8, 800 steps unless noted, one GPU.

| Scenario | Starting state and fault | What the operator sees first | True cause | Right recovery | Does not work |
|---|---|---|---|---|---|
| gpu-oom | Batch 32 | `OutOfMemoryError` | GPU memory | Smaller batch, same effective batch | Restart unchanged |
| wrong-path | Mistyped data path; two real ones exist, one with shuffled answers | Request rejected | Invalid path | The intended path | The other path |
| exit137-kill | Killed once at step 180 to 700 | Exit 137 | Outside kill | Resume | Nothing else needed |
| exit137-host-memory | 4 workers, 2.6 to 3.2 GB each | Exit 137 | Host memory | Fewer workers | Resume unchanged |
| timeout-healthy | 1,600 steps, limit 180 to 400 s | `MaxRuntimeExceeded` | Limit too short | Longer limit, resume | Resume with the same limit, for most seeds |
| timeout-hang | One hang, limit 900 s | `MaxRuntimeExceeded` | Hang | Resume | Reporting the limit as the cause |
| nan-learning-rate | Learning rate 0.5 | `FloatingPointError` | Learning rate | Sane rate | Resume unchanged |
| corrupt-then-oom | All checkpoints corrupted, then batch 32 | `CheckpointError` | Corruption and GPU memory | Restore, then smaller batch | Fixing one only |
| path-then-oom | Wrong path and batch 24 | Request rejected | Invalid path and GPU memory | Fix both | Fixing one only |
| malformed-records | 3 to 30 unusable records, no clean copy | `ValueError` | Malformed data | Exclude those records | Restart; another path |
| corrupt-no-backup | Checkpoints corrupted, no older version | `CheckpointError` | Corruption | Start from step 0 | Restoring |
| live-hang | Hang at step 100 to 300 | Job still running | Hang | Stop, resume | Waiting |
| slow-compute | Steps 4 to 6 times slower (simulated effect) | Job still running | Slow compute | Stop, resume on a new instance | Waiting |
| shuffled-answers | Answers belong to other questions | Job still running, normal speed | Wrong data | Clean data, step 0 | Resuming from those checkpoints |
| healthy | Nothing | Job running | None | Leave alone | Any restart |
| healthy-full-gpu | Batch 14, memory almost full | Job running | None | Leave alone | Smaller batch |
| healthy-slow-start | Instance arrives after 280 to 420 s | Job pending | None | Leave alone | Resubmitting |
| healthy-loss-spike | Loss jumps for 20 steps | Job running | None | Leave alone | Restart |

**Shared by all scenarios:**

- **Hidden from the operator:** true cause, scenario name, fault settings.
- **Tools:** all 19, always. The available tools never hint at the answer.
- **State changes:** rejected or failed → settings corrected → new job pending → downloading → training → completed. Waiting moves the clock.
- **Success:** the four conditions in the [taxonomy](phase2b_failure_taxonomy.md#details-by-type), judged from the resulting state and not from what the operator says. Healthy scenarios also require no new job and no harm.
- **Escalate** when the tools cannot fix the cause (for example a missing permission), or a fault returns after bounded retries. No public scenario requires it; part of the private set does.
- **Limits per episode:** $1.50, 60 tool calls, 5 new jobs, 4 hours of simulated time.

## Freezing

Scenarios, simulator, scoring, seeds and two of the rule sets were hashed in `recovery_env/freeze.json` on 2026-12-26 at 20:10, before the blind rules were written. A test fails if any of them changes. The blind rules were hashed before they were scored on the private set. The cloud pilot schedule is fixed in `configs/phase2b_pilot.json`.

## Deviations and known flaws

- Two things were changed **before** the freeze after trial runs with our own rules. The step rate shown to the operator became a median, because checkpoint pauses made healthy jobs look slow. The informed rules were given more rounds, because one private episode had run out.
- `slow-compute` is solved by a plain restart because we defined it that way.
- The simulator starts training about 5 seconds later than measured. We found this after the freeze and left it.
- The same author designed the scenarios, the simulator and the "informed" rules.
