# Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Public dataset analysis and failure taxonomy | **Complete** (2026-12-25) |
| 1 | Terraform infrastructure and SageMaker training baseline | Not started; awaiting approval |
| 2 | Controlled fault injection and recovery dataset | Not started |
| 3 | Rule-based diagnosis and recovery baseline | Not started |
| 4 | LLM-based recovery agent | Not started |
| 5 | Post-training with SFT and GRPO | Not started; gated |
| 6 | Continual learning from recovery feedback | Not started |

## What Phase 0 changes

- **Phase 1:** one small job with checkpoint and resume. Add a runtime limit and a budget alarm before any GPU job.
- **Phase 2:** start with rank hang, rank killed, NaN loss, and transient versus persistent crash. Include no-fault controls and corrupt checkpoints. Mark simulated telemetry as simulated.
- **Phase 3:** compare with SageMaker's built-in retry and cluster repair as well as our own rules.
- **Phase 4:** no destructive tools. Costly actions need a policy check or human approval.
- **Phase 5:** begin only if rules leave measurable headroom and outcomes are verified automatically. Train locally; use SageMaker for held-out evaluation.

## Open questions

1. How did ByteDance label nodes as faulty? (Needs the full Reflex paper.)
2. Is a claim limited to software faults and simulated hardware effects sufficient?
3. Can training containers shape network traffic? (Test in Phase 1.)
