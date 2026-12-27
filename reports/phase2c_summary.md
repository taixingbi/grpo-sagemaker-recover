# Phase 2C summary: generalization benchmark and frontier model pilot

**Decision: NO-GO.** A frontier LLM agent (Claude Opus 5.6) and strong generic rules (B3) each solve 59 of 62 new private scenarios. The agent shows no advantage. Everything here is simulated; no AWS job was run.

| Method | Private scenarios solved | Exact causes | False success claims |
|---|---|---|---|
| B0 text rules | 25 of 62 | 26% | 8.1% |
| B1 original rules | 37 of 62 | 47% | 0% |
| B2 revised rules | 38 of 62 | 50% | 0% |
| **B3 generic rules** | **59 of 62** | 91% | 1.6% |
| **LLM agent, Opus 5.6** | **59 of 62** | 98% | 3.2% |
| Haiku 5.5, exploratory | 56 of 62 | 98% | 8.1% |

Opus against B3: difference 0 points, 95% interval −10 to +9.

## Findings

1. **Rules for known faults do not generalize.** B2 solved 20 of 20 in Phase 2B and 61% here. Part of that gap is that it does not know the new settings.
2. **Generic procedures do.** B3 solves 13 of 14 scenarios with mechanisms absent from the development set. Its author had read the simulator, which helps it.
3. **The LLM agent matches B3 without that help**, from a one-page prompt. It names causes slightly more often.
4. **False claims came from changing the experiment**, not from inventing results: another base model or shorter sequences.
5. **The benchmark is nearly exhausted.** A cheap untrained model reaches 90%, so there is little for SFT or GRPO to improve.

## What was built

- Simulator v3 with 3 new tools, 10 settings, and faults described as data; older versions unchanged.
- 90 scenarios in six tracks: 28 public, 62 private with 35 distinct fault mechanisms, 21 of them in no public set.
- B3, an agent interface over MCP that is not tied to one model, and criteria registered before scoring.
- Sign-in that refuses every identity except the operator session, and a hold file that blocks AWS during the suspension.

## Limits

- **Not checked on SageMaker.** Several mechanisms rest on assumptions; the disk size setting may not even apply to this instance type.
- **One model family** wrote the scenarios, rules and audit, and was tested.
- One agent setup, two seeds. The interval leaves room for about 10 points either way.
- The private set is used up as a clean test.

## Still open

- AWS account suspended. Pilot cases P5 to P9 pending; P1 to P4 and their evidence unchanged.
- SFT, GRPO and small-model training: not started, not justified.

## Reports

[Design](phase2c_generalization_design.md), [dataset audit](phase2c_dataset_audit.md), [simulator validation](phase2c_simulator_validation.md), [rule results](phase2c_rule_baseline_results.md), [agent results](phase2c_frontier_agent_results.md), [failure analysis](phase2c_failure_analysis.md), [decision](phase2c_research_decision.md)
