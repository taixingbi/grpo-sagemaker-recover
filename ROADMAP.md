# Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Public dataset analysis and failure taxonomy | **Complete** (2026-12-25) |
| 1 | Minimal Terraform infrastructure and SageMaker training baseline | **Complete** (2026-12-26) |
| 2A | Small-scale controlled fault injection | Not started; needs approval |
| 2B | Recovery dataset construction | Not started |
| 3 | Rule-based diagnosis and recovery baseline | Not started |
| 4 | LLM-based recovery agent | Not started |
| 5 | Post-training with SFT and GRPO | Not started; gated |
| 6 | Continual learning from recovery feedback | Not started |

## What we learned, and what it changes

- **2A:** start with out of memory, process kill, corrupt checkpoint, bad S3 path and timeout, plus no-fault controls. All fit one GPU. Rank-hang and rank-kill scenarios need several GPUs in one node, such as ml.g5.12xlarge, and a change to the allowed instance types.
- **2A:** record the true cause where an agent cannot read it. Mark simulated faults as simulated.
- **2B:** report start-up time (about 5 minutes per attempt) separately from decision quality.
- **3:** compare with SageMaker's built-in retry and cluster repair as well as our own rules.
- **4:** give the agent a narrower role without delete permission, and a spending limit across jobs.
- **5:** begin only if rules leave measurable headroom. Train locally; use SageMaker for held-out evaluation. First check that the local environment agrees with SageMaker: Phase 1 already found one difference that mocks missed.

## Open questions

1. How did ByteDance label nodes as faulty? (Needs the full Reflex paper.)
2. Is a claim limited to software faults and simulated hardware effects sufficient?
3. Does recovery also work after an unclean end, such as SIGKILL?
