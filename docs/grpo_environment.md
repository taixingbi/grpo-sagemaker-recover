# From SageMaker operations to a GRPO environment

Design notes only. Nothing here is implemented, and no model was trained. This extends [grpo_feasibility.md](../reports/grpo_feasibility.md) with what Phase 1 built.

```text
Public failure datasets -> SageMaker fault injection -> Recovery trajectories
-> Local executable environment -> Rule baseline -> LLM baseline -> SFT -> GRPO
-> Real SageMaker evaluation -> Continual learning
```

## What exists now

| Need | Phase 1 component | Gap |
|---|---|---|
| Observable state | `jobs.metadata`, `failure_evidence`, `logs.events`, `metrics.instance_metrics` | No live progress monitor, so a hang shows only as missing events |
| Diagnostic tools | `status`, `collect`, `checkpoints` | Need stable tool schemas and size limits |
| Recovery actions | `submit --attempt N`, `stop` | No parameter changes between attempts |
| Verifiable outcome | `verify_model`, `eval_loss`, checkpoint checks | Need fault-free reference runs and a tolerance |
| Cost and latency | Billable seconds and status transition times | Need a per-episode total |
| Hard limits | Operator role, runtime limit, approval check | Need a budget across jobs |
| Hidden ground truth | None | Injection must record the cause where the agent cannot read it |

## Measurements per episode

- **Recovery latency:** from failure to the first new step past the failed step.
- **GPU time wasted:** billed seconds that produced no retained progress.
- **Recovery cost:** billable seconds of all attempts times price.
- **Outcome:** verified against a reference, not taken from job status.

## Actions and permission

| Action | Permission |
|---|---|
| Read status, logs, metrics, checkpoints | Agent |
| Resume from a verified checkpoint, within budget | Agent |
| Stop a job, change hyperparameters | Policy check |
| Change instance type, raise a limit | Human |
| Change IAM, request quota, delete checkpoints | Never exposed. The operator role can delete objects for cleanup, so **an agent needs a narrower role without delete** |

## Local environment and its validity

Rollouts belong on local hardware; SageMaker is for held-out evaluation. The local environment runs the same `training/train.py` and returns the same record formats. It differs from SageMaker in start-up delay, S3 synchronization, capacity and hardware faults.

It must earn trust before use: run the same faults in both, then compare failure records, event order and which action succeeds. Report the disagreement rate. If it is high, local reward does not measure real recovery.

## Open risks

- Rules may solve most of these scenarios. Then GRPO is not justified, and that is a valid result. **We do not assume GRPO will win.**
- SFT data written from rules would teach the rules.
- With few fault types, a policy can memorize them. Hold out whole fault types.
