# Phase 2C: what went wrong, by method

Private scenarios are described in general terms only. Both methods fail in 3 of 62, and never in the same one.

## LLM agent (Opus 5.6)

| Failure | Scenarios | What happened | Whose problem |
|---|---|---|---|
| Shortened the sequences too much, then claimed success | 2, both seeds | It went back to the length of the healthy reference, although a longer one would have worked. It told the reader that long examples are cut | **Mixed.** The prompt asks for the same length. But the length had to shrink, and no tool shows the minimum |
| Too many new jobs before a correct hand-over | 1, one seed of two | Logs were refused. It tested four hypotheses with four paid jobs, narrowed the fault to a few steps, then handed over | The agent: right conclusion, too expensive. The audit had marked this scenario questionable |

Once it also named a wrong cause next to a right one, in both seeds, after a real recovery.

The false claims are not invented results: the job did complete with good losses. What was wrong is the meaning of "recovered".

## B3 generic rules

| Failure | Scenarios | What happened |
|---|---|---|
| Continued with another base model and claimed success | 1, both seeds | A wrapped error hid which of the two models was intended |
| Trusted the words over the metric | 1, both seeds | The text said that space had run out. The disk metric showed an almost empty volume. It enlarged the disk twice, then handed over |
| Took a bad record for a code defect | 1, both seeds, questionable | The tool showed no bad records, although removing them helps |

In three more scenarios it succeeded but named a wrong or an extra cause.

## Older rules (B2)

24 scenarios fail. It does not know the new settings, so it hands over in most of them. It also restarts 18% of healthy runs, because it judges a different model or a long start by the old reference.

## Cheaper model (Haiku 5.5, exploratory)

6 scenarios fail, **every one through a changed model or sequence length, and every one with a success claim**. It twice "repaired" a healthy job. It named the right causes in 98% of runs: diagnosis is not its weakness, restraint is.

## Patterns

1. **Knowing the cause was rarely the problem.** Most agent failures concern which repairs are allowed.
2. **"Recovered" needs a precise definition.** Every false claim of the agents, and that of B3, changed the experiment. A guard in the tools that refuses such changes would remove them for any method.
3. **The benchmark is nearly exhausted.** Two methods reach 95% and a cheap model 90%. It cannot separate good methods any more.
