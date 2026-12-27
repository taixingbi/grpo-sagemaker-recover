# Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Public dataset analysis and failure taxonomy | **Complete** (2026-12-25) |
| 1 | Minimal Terraform infrastructure and SageMaker training baseline | **Complete** (2026-12-26) |
| 2A | Small-scale controlled fault injection | **Complete** (2026-12-26) |
| 2B | Complex fault benchmark, local environment, difficulty audit | **Current.** Local work complete (2026-12-26); cloud pilot 4 of 9 cases done |
| 3 | Rule-based diagnosis and recovery baseline | Not started; largely answered in 2B |
| 4A | Frontier model agent | Not started; **NO-GO recommended** |
| 4B | Small model agent | Not started; NO-GO recommended |
| 5A | Post-training with SFT | Not started; NO-GO recommended |
| 5B | Post-training with GRPO | Not started; NO-GO recommended |
| 6 | Online continual learning | Not started |

## What we learned, and what it changes

- **Rules are nearly enough.** In 2B, rules written without seeing the private scenarios solved 11 of 12. An agent has almost nothing to gain on this benchmark, so phases 4A to 5B should not start on it. See the [summary](reports/phase2b_summary.md).
- **This is provisional.** The rules misread 2 of the first 4 real failures ([pilot](reports/phase2b_pilot_results.md)).
- **The cloud pilot could change this.** If real SageMaker evidence differs from the simulator in 3 or more of 9 cases, we correct the simulator and score the rules again.
- **To reopen phases 4 and 5,** first find a problem where strong rules clearly fail, for example many different codebases, unstructured logs or multi-node jobs.
- **Before any agent touches AWS:** a narrower role without delete permission, and a spending limit across jobs. SageMaker enforces its runtime limit late and does not count download time.
- Report start-up time separately from decision quality. It takes 5 to 9 minutes per attempt.

## Open questions

1. How did ByteDance label nodes as faulty? (Needs the full Reflex paper.)
2. Is a claim limited to software faults and simulated hardware effects sufficient?
3. Is the two-minute delay before SageMaker enforces a runtime limit the same for other instance types and Regions?
4. Are real SageMaker logs and metrics as easy to read as the simulator's? (The cloud pilot tests part of this.)
