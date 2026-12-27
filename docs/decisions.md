# Research decision log

Newest first. Dates are when the decision was made.

| Date | Decision | Why |
|---|---|---|
| 2026-12-26 | Treat the NO-GO as **provisional** | Blind rules misdiagnosed 2 of the first 4 real pilot cases ([pilot](../reports/phase2b_pilot_results.md)) |
| 2026-12-26 | Owner approved $10 for the 14-job Phase 2B pilot | Tests whether the simulator is too clean |
| 2026-12-26 | **Recommend NO-GO** for an LLM agent, SFT and GRPO on the Phase 2B benchmark. Awaiting the owner's decision | Blind rules solve 11 of 12 private scenarios ([audit](../reports/phase2b_rule_baseline_audit.md)) |
| 2026-12-26 | Do not make scenarios harder after seeing the scores | That would fit the benchmark to the wanted answer |
| 2026-12-26 | Have the strong rules written by an author who cannot see the private scenarios | The scenario author's own rules are not a fair test |
| 2026-12-26 | Freeze scenarios, simulator and scoring by hash before the blind rules exist | Prevents silent tuning |
| 2026-12-26 | Keep 12 scenarios private, split by failure mechanism | The repository is public |
| 2026-12-26 | Simulate slow compute only, and say so | We cannot cause a hardware slowdown |
| 2026-12-26 | Ledger keeps the full reservation if AWS reports no billed time | Missing billing is not zero cost |
| 2026-12-26 | Phase 2A: lengthen the timeout runs to 800 steps after two failed injections; keep both failures | The healthy run finished before the limit took effect |
| 2026-12-26 | Phase 2A: raise the maximum cost per job from $0.37 to $0.55 | Download time is billed but not limited |
| 2026-12-25 | Study software failures on one GPU; make no claim about hardware | We cannot cause or observe hardware failures on SageMaker |
