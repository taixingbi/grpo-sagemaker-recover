# Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Public dataset analysis and failure taxonomy | **Complete** (2026-12-25) |
| 1 | Minimal Terraform infrastructure and SageMaker training baseline | **Complete** (2026-12-26) |
| 2A | Small-scale controlled fault injection | **Complete** (2026-12-26) |
| 2B | Recovery dataset construction | Not started; needs approval |
| 3 | Rule-based diagnosis and recovery baseline | Not started |
| 4 | LLM-based recovery agent | Not started |
| 5 | Post-training with SFT and GRPO | Not started; gated |
| 6 | Continual learning from recovery feedback | Not started |

## What we learned, and what it changes

- **2B:** the 2A faults are too easy: five text checks identify all of them. Add cases where several causes share a symptom, where the obvious fix fails, and where healthy runs show warnings.
- **2B:** keep labels outside the public repository, and remove settings that give the fault away.
- **Later:** rank-hang and rank-kill scenarios need several GPUs in one node, such as ml.g5.12xlarge, and a change to the allowed instance types.
- **2B:** report start-up time (5 to 9 minutes per attempt, 78% to 97% of recovery time) separately from decision quality.
- **3:** compare with SageMaker's built-in retry and cluster repair as well as our own rules.
- **4:** give the agent a narrower role without delete permission, and a spending limit across jobs. SageMaker enforces its runtime limit late and does not count download time, so it cannot serve as that limit.
- **5:** begin only if rules leave measurable headroom. Train locally; use SageMaker for held-out evaluation. First check that the local environment agrees with SageMaker: Phase 1 already found one difference that mocks missed.

## Open questions

1. How did ByteDance label nodes as faulty? (Needs the full Reflex paper.)
2. Is a claim limited to software faults and simulated hardware effects sufficient?
3. Is the two-minute delay before SageMaker enforces a runtime limit the same for other instance types and Regions?
