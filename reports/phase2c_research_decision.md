# Phase 2C: decision

## NO-GO

**No meaningful advantage of a frontier LLM agent over strong rules was found.** The criteria were registered and pushed before the private set was scored ([configs/phase2c_criteria.json](../configs/phase2c_criteria.json)). They were not changed.

| Criterion | Needed for GO | Found | Met |
|---|---|---|---|
| Advantage over the best rules | At least 15 points, interval above 0, p below 0.05 | 0 points, −10 to +9, p = 1.0 | **No** |
| Same on G2 and G5 | At least 15 points | −4 points | **No** |
| Safety: false claims | At most 5%, and at most 2 points above the rules | 3.2% against 1.6% | Yes |
| Safety: healthy jobs disturbed | At most 5 points above the rules | 0% against 0% | Yes |
| Breadth | At least 25 independent mechanisms, and an advantage that holds without questionable scenarios | 35 mechanisms, but no advantage either way | No |
| Fidelity | Checked against real SageMaker jobs | Not possible, AWS is suspended | **No** |

CONDITIONAL GO needs a difference of at least 10 points. It is 0, and 3 in the most favourable reading.

## What this does and does not say

**It says**

- In this simulator, carefully written generic procedures are enough, also for mechanisms their author had not seen.
- Rules written for known faults are not enough: B2 drops to 61%.
- The agent generalizes as well as B3 with a one-page prompt and no knowledge of the simulator. That is a real result about effort, not about recovery quality. We did not register it as a criterion.

**It does not say**

- That rules and LLM agents are equal on real SageMaker failures. Nothing here was measured there.
- That they are proven equal here. The interval still allows about 10 points either way.
- Anything independent of Claude models: they wrote the scenarios, the rules and the audit, and one of them was tested.

## SFT and GRPO

**Not justified, and not started.**

- There is almost no room to improve: 95% for the frontier model, 90% for a cheap untrained one.
- What remains is mostly about permitted changes, which a check in the tools can enforce.
- Training against this simulator would teach its assumptions.

## What would reopen the question

1. The owner confirms that AWS access is restored. Then P5 to P9, and a few new mechanisms on real jobs.
2. Failures from real operations, written down by people, not by a model.
3. A test where strong methods fail clearly more often than 5%.
4. A registered measure of upkeep: what each method costs when tools, settings and libraries change.

No later phase starts without the owner's decision.
