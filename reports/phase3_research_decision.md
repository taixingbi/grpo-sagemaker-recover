# Phase 3: decision

## CONDITIONAL GO, for one small evaluation of diagnosis only

**NO-GO** for localization, for recovery decisions, for building an agent, and for SFT and GRPO.

It is a weak "conditional go". It allows one step without cost: an [inventory of real incidents](phase3_experimental_roadmap.md). If that finds fewer than 20 useful cases, the answer becomes NO-GO.

## The criteria of the brief

| GO needs | Found | Met |
|---|---|---|
| A meaningful open problem | Confirming the cause of ambiguous hangs, NaN and slowdowns is still manual at large operators | Yes, but rare: about 1 to 2% of interruptions have no known cause |
| Deterministic automation looks insufficient | Several operators say so for these cases. No fair test exists | **Not shown** |
| Observations and labels can be obtained | Tens of written incidents, some with raw evidence | **Partly** |
| The hypothesis can be refuted | Yes, by the inventory | Yes |
| Distinguishable from existing work | Only as an evaluation. Agents, and SFT and GRPO on synthetic diagnosis, exist | **Partly** |

GO is not reached. All four conditions for CONDITIONAL GO apply: the gap is unverified, public data support diagnosis but not recovery, real infrastructure is needed to establish feasibility, and the performance of strong baselines is unknown.

## By task

| Task | Decision | Reason |
|---|---|---|
| **A. Diagnosis** | **CONDITIONAL GO** | Best evidence of an open problem, and a cheap test exists |
| **B. Localization** | **NO-GO** | Comparing ranks works well with instruments. Without them, public data lack the evidence: 32 of 98 jobs at best |
| **C. Recovery decision** | **NO-GO** for now | No real data with outcomes. No sign that current decisions are often wrong. We would be testing our own simulator again |
| **An LLM agent as a product** | **NO-GO** | NVIDIA, AWS and AMD have them. Another one would be a wrapper |
| **SFT and GRPO** | **NO-GO** | See below |

## SFT and GRPO

- **It was tried.** On synthetic GPU training failures, SFT took a small model from 0.309 to 0.828. GRPO added 0.002 on the same test ([source](https://arxiv.org/abs/2611.07639)). That is one model and one seed.
- **There are no data to train on.** Fewer than a hundred real incidents exist, and none with alternative outcomes.
- **It could become justified** if all of these hold: a frontier model clearly beats strong rules on real cases, a small model does not, SFT leaves a gap, and a real environment can verify the outcome. None holds today. In 5G networks, SFT with RL did far better than either alone, so the question is open in general.

## What could change this decision

| Finding | Effect |
|---|---|
| 20 or more incidents where rules fail although the evidence is enough | Go on to a comparison of rules and LLM |
| Fewer than 20 | **Stop this direction** |
| NVIDIA or others publish such a comparison | Stop, or reproduce it |
| Someone offers private incident data with outcomes | Reconsider task C |
| Tests on two nodes show that existing tools name the cause in 90% or more | Stop |

## Limits of this decision

- Most papers were read in part, by language model agents. We checked the quotes that matter most.
- The incident counts are approximate, and came from one reading by a model.
- The full Reflex paper was not accessible. If its labels are well founded, the ByteDance trace gains value, but its limit of 32 jobs stays.
- Most evidence comes from very large clusters. Small teams, with less instrumentation, may have a larger gap. We found no data about them.

No later phase starts without the owner's decision.
