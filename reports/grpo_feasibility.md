# GRPO feasibility

Analysis only; no model was implemented or trained.

## Conclusion

**GRPO looks feasible for a narrow set of injected faults, and is not feasible from the public datasets alone.** The datasets contain no actions, outcomes or costs, so they offer nothing to compute a recovery reward from. They can inform which scenarios to build and how misleading alerts should be.

## Scenario suitability

| Scenario | State observable | Outcome verifiable | Several plausible actions | Suitability |
|---|---|---|---|---|
| Rank hang | Yes | Yes | Yes: wait, inspect, stop and resume | High |
| NaN loss | Yes | Yes | Yes: roll back how far, change what | High |
| Rank killed or node loss | Yes | Yes | Some: retry, resume, change instance | High |
| Process crash, dataloader error | Yes | Yes | Some: retry or fix | High for transient versus persistent |
| Object-store error | Yes | Yes | Some | Medium |
| Degraded link | Partly | Partly: speed must be compared | Yes | Medium |
| CUDA device assert | Yes | Yes | Few | Low; rules should suffice |
| ECC error, silent corruption | Synthetic only | Only within the simulation | Few | Low until real telemetry exists |
| Power, host hardware, unknown | No | No | - | None |

The best training cases are those where **the same symptom has different causes that need different actions**. The ByteDance data supports this: communication alerts are widespread but do not point to the faulty node. Where the symptom determines the action, a rule is cheaper and safer than a learned policy.

## Problem definition

**State:** job status history, `FailureReason`, a log window per rank, utilization metrics, the checkpoint list with validation results, and actions already taken. The injected cause must stay hidden from the agent.

**Actions**

| Risk | Actions | Control |
|---|---|---|
| Read-only | Read logs, metrics, status, checkpoints | Always allowed |
| Reversible | Wait; resume from a validated checkpoint; retry with the same settings | Allowed within a budget |
| Costly or changes results | Stop a running job, change learning rate, change instance type | Policy check, or human approval |
| Forbidden | Delete or overwrite checkpoints, change IAM, exceed the budget, touch other jobs | Not exposed as tools |

**Verification:** the job passes the failed step, loss is finite and close to a fault-free reference, and the correct checkpoint was loaded. A status of `InProgress` or `Completed` is not enough.

**Reward (to be tuned)**

| Component | Source |
|---|---|
| Recovery verified | The checks above |
| Correct diagnosis | The known injected cause |
| Lost progress | Steps repeated since the checkpoint |
| Cost and time | Billable seconds, wall-clock time |
| Unsafe attempt | Large penalty, episode ends |

**Reward-hacking risks:** restarting everything, lowering the learning rate to avoid NaN without learning, declaring success early, and always escalating. Include no-fault episodes and unrecoverable faults, so that doing nothing and escalating are sometimes correct.

**Human involvement:** required for costly actions, suspected hardware faults with weak evidence, a repeated failure after one recovery, and any unknown cause. Correct escalation should earn reward.

## The main constraint: rollouts

GRPO compares several attempts from the same starting state. As an illustration, 500 states with 8 attempts each, on two ml.g5.xlarge for 15 minutes, is 4,000 runs, or about **$2,800 per pass**, before the agent's own compute. Each pass also takes 1,000 job-hours.

Recommended approach:

1. **Train against a local environment.** Run small multi-process jobs with injected faults, or replay recorded states where the action's outcome is known.
2. **Start with one-step diagnosis and action choice.** It needs no live execution once cases are recorded.
3. **Use SageMaker for held-out evaluation,** to measure how well local results transfer.

## Gate before Phase 5

- A rule-based baseline exists and leaves measurable headroom. If rules solve the scenarios, GRPO is not justified.
- Outcomes are verified automatically, and repeated runs from one state agree.
- Test scenarios use fault types or symptom combinations absent from training.
- SFT is compared with GRPO on the same split.
