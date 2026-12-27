# Phase 2B summary

**Question:** does diagnosing and recovering failed SageMaker training jobs give a model something worth learning, beyond what good rules can do?

**Answer: not on this benchmark.** We built 30 harder scenarios. Rules written without seeing the 12 private ones solve 11 of them.

**Recommendation: NO-GO** for building an LLM agent, SFT or GRPO on this benchmark. **GO, if you want to check that conclusion on real SageMaker,** for a cloud pilot of about $1.50, within a $10 budget that is not yet approved.

> **Update, 2026-12-26: this recommendation is now provisional.** In the first 4 cloud pilot cases, the same rules named the wrong cause twice, because real SageMaker messages differ from the simulated ones. See the [pilot results](phase2b_pilot_results.md). The text below was written before the pilot.
>
> **Update, 2026-12-27: the NO-GO holds.** We corrected the simulator with the real evidence and scored the rules on 20 new private scenarios. The unchanged rules solve 18, revised rules all 20. See the [second round](phase2b_v2_results.md).

## Results

| Policy | Public scenarios solved, of 18 | Private scenarios solved, of 12 |
|---|---|---|
| Always restart | 4 | 1 |
| Phase 2A rules (five text checks) | 13 | 6 |
| **Rules by an author who had not seen the private set** | 18 | **11** |
| Rules by the scenario author | 18 | 12 |

These are simulated runs. Details and doubts are in the [rule baseline audit](phase2b_rule_baseline_audit.md).

## What we learned

1. **The new scenarios are harder, but not in a way that needs learning.** Ambiguous messages, hidden second faults and silent failures defeat simple text checks. Combining logs, metrics and settings with ordinary rules is enough.
2. **Good rules are now cheap.** An AI agent wrote them in about seven minutes. A trained agent has to beat that.
3. **The strongest gain came from checking, not from cleverness:** compare the loss with a healthy run, check data before paying for a job, and leave healthy jobs alone.
4. **Exit code 137 says little.** In local runs an outside kill, too much memory and a stopped hang all ended with the same code and no message.
5. **The worst failures are silent.** Empty answers train to a loss near zero and a much worse model, without any error.

## What was built

- A [taxonomy](phase2b_failure_taxonomy.md) of 15 failure types: 5 validated on SageMaker, 9 more reproduced locally, 1 only imitated
- A [simulated environment](phase2b_environment_design.md) with [19 tools](phase2b_tool_interface.md), and the same tools for real AWS, not yet used there
- [30 scenarios](phase2b_scenario_design.md) in six families
- A [dataset](phase2b_dataset_audit.md) of 90 public simulated episodes
- A [cloud pilot](phase2b_cloud_validation_plan.md) that is ready but not started, with its [cost](phase2b_cost_estimation.md)

## Limitations

- **The simulator is checked against SageMaker only for the five Phase 2A faults,** and with the same data it was built from.
- Its signals are probably cleaner than real ones, which helps rules.
- 12 private scenarios are few: the true success rate of the blind rules could be as low as 65%.
- One small model, one GPU, one training script. No hardware or multi-GPU failures.

## Where to go from here

| Option | Our view |
|---|---|
| Continue to an LLM agent and GRPO as planned | **No.** At most one of 12 scenarios is left to gain |
| Run the cloud pilot | **Yes, if the result will be published or built on.** It tests the weakest assumption |
| Publish the environment and this negative result | Reasonable after the pilot |
| Look for a harder problem | Possible: many different codebases, unstructured logs, or multi-node jobs, where rules cannot be listed in advance. This needs a new plan and first a rule baseline |

Phase 3 (rule-based baseline) is largely answered by this work.
