# Phase 3: is distributed training failure a problem for an LLM agent?

**Decision: CONDITIONAL GO for one small evaluation study on diagnosis. NO-GO for building or training an agent.** Reasons and conditions are in the [decision](phase3_research_decision.md).

Phase 3 was desk research and CPU analysis of public data. No distributed job was run. No AWS or GPU was used.

## Answers

| Question | Answer |
|---|---|
| What is solved? | Detection, node replacement, restart, resuming, clear error messages, and finding the bad node in well-instrumented clusters |
| What is not? | Confirming the cause of ambiguous failures: hangs, NaN, slowdowns, infrastructure or user code |
| Which task is the strongest direction? | **Diagnosis (A)**, narrowly |
| Is an LLM agent justified? | **Not shown.** Others build them. A fair comparison with strong rules is missing |
| Is SFT or GRPO justified? | **No** |
| Which public data can be used? | Engineers' logbooks, for a small test of diagnosis. Nothing real for recovery |

## The three tasks

| | A. Diagnosis | B. Localization | C. Recovery decision |
|---|---|---|---|
| **Evidence of an open problem** | **Strongest.** Meta, Tencent and ByteDance describe manual work on ambiguous cases | Moderate from logs alone, weak with instruments | Weakest. Nobody reports wrong decisions |
| **Strong existing methods** | NVIDIA Attribution, flight recorder analysis | Meta's hang tool (97.8%), Minder, CCL-D, NCCL RAS | Fixed order of actions (ByteRobust), Unicron, Mission Control |
| **Public real data** | Tens of incidents | One trace with unclear labels, about 29 logbook incidents | **None** |
| **Can we test it without GPUs?** | Partly | Hardly | No |
| **Assessment** | Worth one cheap test | Do not pursue | Cannot be evaluated now |

A right diagnosis does not imply a right recovery. In Phase 2C the agents mostly knew the cause and failed on which repairs are allowed. In production the reverse is common: a restart works although nobody knows the cause.

**The case against, stated fairly**

- Unknown causes are rare: 1.7% of interruptions at Llama 3, 1.0% in Meta's run on 32,000 GPUs.
- Good instruments and exact replay solved several of the hard cases. An LLM cannot reason from evidence that was never recorded.
- In the ByteDance trace, a faulty node raised an alert in only 32 of 98 jobs. In the BLOOM log, 13 of 35 failure groups contain no error that can be a cause. **Often the problem is missing evidence, not missing reasoning.**

## Where an agent might help

"Rules" means a strong method without an LLM.

| Candidate | Why automation may fall short | What it would take | Evidence for the gap | Could rules solve it? | Smallest test that could refute it |
|---|---|---|---|---|---|
| **Incomplete telemetry** | Rules expect certain signals | Know what is missing, and ask for it | AMD states it; ByteDance and BLOOM show missing evidence | **Partly**: StallRelay has an "unknown" state | Remove one source at a time from solved cases. Refuted if rules that may abstain lose no more than the LLM |
| **Contradicting ranks** | Fixed thresholds, first error wins | Weigh sources, reconstruct the order | Ray leaves this to a person | **Probably**: compare ranks, find who did not arrive | Two CPU ranks that disagree. Refuted if flight recorder analysis names the culprit |
| **Unknown topology** | Rules need the map | Infer groups from logs | Weak, no source found | Yes, topology can usually be read from the scheduler | Not worth testing first |
| **Ambiguous causes** | One symptom, several causes | Combine code, logs and history | **Strongest**: ByteRobust, ARGUS, Meta | **Unknown** | The logbook inventory below |
| **New mechanisms** | No rule exists | General knowledge | 2C: old rules fell to 61%, **but generic rules reached 95%** | Yes, in our simulator | Fresh incidents after a cutoff date |
| **Several faults at once** | Rules stop at the first | Keep several hypotheses | AMD states it. Minder: under 1% of cases | Partly | Combine two solved cases. Rare, so of limited value |
| **Failed first recovery** | Restart limits repeat the action | Update the belief after a failure | OPT: 5 of 46 incidents came back soon | **Partly**: ByteRobust escalates in a fixed order | Replay the five. Too few to conclude |
| **Changing decisions** | Fixed policies | Weigh cost over time | None found | Yes: Unicron uses a cost model | Not testable with public data |
| **Actions that need more evidence** | Tests take time, so they are skipped | Choose the most informative test | TSGuard chooses tests and saves 63% of the time | **Partly**: order the tests by cost | Compare with a fixed order of tests |

Only **ambiguous causes** has strong evidence for the gap and no clear answer about rules. Missing telemetry comes second.

## What would be new

- **Not new:** an LLM agent for training failures, stop or restart by an LLM, SFT or GRPO for training diagnosis on synthetic tasks, a simulated GPU cluster benchmark.
- **Possibly new:** a fair comparison of an LLM with strong rules on real, ambiguous training failures, with missing evidence and a right to abstain. This is an evaluation, not an algorithm. A negative result would be useful too.
- **The window is narrow.** NVIDIA is working on an evaluation tool, and GC-Bench appeared this month.

## Reports

[Literature](phase3_literature_audit.md) · [datasets](phase3_public_dataset_audit.md) · [failure types](phase3_failure_taxonomy.md) · [existing automation](phase3_existing_automation_analysis.md) · [baselines](phase3_baseline_feasibility.md) · [roadmap](phase3_experimental_roadmap.md) · [decision](phase3_research_decision.md)
