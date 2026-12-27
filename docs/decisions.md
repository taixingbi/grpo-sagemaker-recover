# Research decision log

Newest first. Dates are when the decision was made.

| Date | Decision | Why |
|---|---|---|
| 2026-12-27 | **CONDITIONAL GO** for one evaluation of diagnosis; **NO-GO** for localization, recovery decisions, an agent, SFT and GRPO | The gap is real but rare and untested, and public data have no recovery outcomes ([decision](../reports/phase3_research_decision.md)) |
| 2026-12-27 | Next experiment is an inventory by people, with a limit of 20 useful incidents | It costs nothing and can end the project |
| 2026-12-27 | Do not commit the BLOOM log or excerpts | It states no licence |
| 2026-12-27 | Run no Gloo experiment in Phase 3 | The brief allows proposing later stages, not starting them |
| 2026-12-27 | **NO-GO** after Phase 2C. No SFT, no GRPO | Agent and generic rules tie at 59 of 62; registered criteria needed 15 points ([decision](../reports/phase2c_research_decision.md)) |
| 2026-12-27 | Keep the hidden minimum length in the score, and report the result without it as well | Criteria must not change after scoring; the conclusion is the same |
| 2026-12-27 | Use the signed-in Claude Code CLI for the agent | An existing interface: no API key, no purchase, no paid overage |
| 2026-12-27 | Compare the agent with the best rules, chosen after scoring | Favours the rules, so an advantage would be real |
| 2026-12-27 | Let the author of B3 read the simulator | The rules must be as strong as possible |
| 2026-12-27 | Have the private set written by another model than the one tested, and audited by a third agent | Limits shared bias; all are still Claude models |
| 2026-12-27 | Block all AWS use with a file until the owner confirms access | The owner confirmed the account suspension |
| 2026-12-27 | **Keep the NO-GO** for an agent, SFT and GRPO on this benchmark | Unchanged rules solve 18 of 20 new private scenarios with real evidence, revised rules 20 ([second round](../reports/phase2b_v2_results.md)) |
| 2026-12-27 | Leave two scoring gaps in the frozen simulator and report them | Changing it after the private set existed would weaken the freeze |
| 2026-12-27 | Keep the AWS incidents out of the benchmark | Their cause is unknown, so there is no true answer to score |
| 2026-12-27 | Refuse any AWS key without a role session | A failed sign-in had fallen through to the `default` profile ([incident](../reports/incident_2026-12-26_aws_access.md)) |
| 2026-12-27 | Correct the simulator at 2 differing pilot cases instead of 3, as version 2 beside version 1 | The replay showed that both differences mislead the rules |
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
