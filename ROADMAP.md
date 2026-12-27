# Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Public dataset analysis and failure taxonomy | **Complete** (2026-12-25) |
| 1 | Minimal Terraform infrastructure and SageMaker training baseline | **Complete** (2026-12-26) |
| 2A | Small-scale controlled fault injection | **Complete** (2026-12-26) |
| 2B | Complex fault benchmark, local environment, difficulty audit | Local work complete (2026-12-27); cloud pilot paused at 4 of 9 cases |
| 2C | Generalization benchmark and frontier model pilot, simulated | **Complete** (2026-12-27): NO-GO |
| 3 | Feasibility study: failures in distributed training | **Complete** (2026-12-27): CONDITIONAL GO for one evaluation of diagnosis, otherwise NO-GO |
| (old 3) | Rule-based diagnosis and recovery baseline | Answered in 2B and 2C |
| 4A | Frontier model agent | Pilot done in 2C, simulated only; **NO-GO recommended** |
| 4B | Small model agent | Not started; NO-GO recommended |
| 5A | Post-training with SFT | Not started; NO-GO recommended |
| 5B | Post-training with GRPO | Not started; NO-GO recommended |
| 6 | Online continual learning | Not started |

## What we learned, and what it changes

- **Distributed training is not automatically a better problem.** Restart, node replacement and locating the bad node are mostly solved. Confirming the cause of ambiguous failures is not, but such failures are rare ([feasibility](reports/phase3_distributed_training_feasibility.md)).
- **LLM agents for this exist already,** and SFT with GRPO was tried on synthetic training failures: GRPO added almost nothing ([literature](reports/phase3_literature_audit.md)).
- **Next, only if the owner decides:** people sort about 92 real incidents by whether the evidence was enough and whether rules decide them. Fewer than 20 useful cases ends this direction ([roadmap](reports/phase3_experimental_roadmap.md)).
- **Generalization alone does not favour an LLM agent.** In 2C, generic rules and Claude Opus 5.6 each solve 59 of 62 private scenarios; older rules solve at most 38 ([decision](reports/phase2c_research_decision.md)). An untrained cheap model solves 56, so SFT and GRPO have little to improve here.
- **Also open since 2C:** real failures. Restore AWS access, finish P5 to P9, collect failures that people wrote down, and measure upkeep as tools change.
- **Rules are nearly enough.** In 2B, rules written without seeing the private scenarios solved 11 of 12. An agent has almost nothing to gain on this benchmark, so phases 4A to 5B should not start on it. See the [summary](reports/phase2b_summary.md).
- **It still holds with real evidence.** The rules misread 2 of the first 4 real failures ([pilot](reports/phase2b_pilot_results.md)). We corrected the simulator and scored them on 20 new private scenarios: 18 solved unchanged, 20 after revision ([second round](reports/phase2b_v2_results.md)).
- **Rules break on unfamiliar wording.** Two of six reworded messages defeated the revised rules. Phase 2C followed this lead.
- **The pilot is paused.** Resume at P5 only after the owner restores AWS access and the [refused jobs](reports/aws_job_rejections_2026-12-26.md) are explained.
- **To reopen phases 4 and 5,** first find a problem where strong rules clearly fail, for example many different codebases, unstructured logs or multi-node jobs.
- **Before any agent touches AWS:** a narrower role without delete permission, and a spending limit across jobs. SageMaker enforces its runtime limit late and does not count download time.
- Report start-up time separately from decision quality. It takes 5 to 9 minutes per attempt.

## Open questions

1. How did ByteDance label nodes as faulty? (Needs the full Reflex paper.)
2. Is a claim limited to software faults and simulated hardware effects sufficient?
3. Is the two-minute delay before SageMaker enforces a runtime limit the same for other instance types and Regions?
4. Are real SageMaker logs and metrics as easy to read as the simulator's? Partly answered: no. They are longer and noisier, and one AWS message was unknown to us. P5 to P9 remain.
