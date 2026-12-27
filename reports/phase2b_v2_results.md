# Phase 2B, second round: rules against realistic evidence

**The NO-GO for training an agent on this benchmark holds.** After we gave the simulator real SageMaker messages, logs and metric noise, revised rules recovered **all 20** new private scenarios. The old rules, unchanged, recovered 18.

All scores here are **simulated**. Only the replay section uses real evidence. No AWS call, GPU, SFT or GRPO was used.

## Results

A scenario counts as solved only if all five seeds succeed. Seeds are not extra scenarios.

| Rules | Public, of 26 | **New private, of 20** | 95% interval | New private, fix **and** exact cause | Old private set with new evidence, of 12 |
|---|---|---|---|---|---|
| Always restart | 8 | 3 | 5 to 36% | 0 | 1 |
| Five text checks | 17 | 10 | 30 to 70% | 7 | 5 |
| **Old blind rules, unchanged** | 23 | **18** | 70 to 97% | 15 | 10 |
| **Revised rules** | 26 | **20** | 84 to 100% | 18 | 10 |

- Neither rule set ever claimed success for a bad result.
- Both left all five healthy jobs of the new set alone. In the old private set, each disturbed a healthy job in one episode.
- The old set is a second look: it had been scored once before, although the revised rules' author never saw it.
- Our plan said to reopen the agent question if the blind rules fell below 80%. They reached 90% on the new set and 83% on the old one. **With so few scenarios, the lower ends of the intervals (70% and 55%) do not rule out a true value below 80%.**

### By kind of problem, new private set

| Kind | Scenarios | Old rules solved | Revised rules solved | Revised, with exact cause |
|---|---|---|---|---|
| Ambiguous symptoms | 5 | 5 | 5 | 4 |
| Compound failures | 5 | 4 | 5 | 5 |
| First recovery fails | 5 | 4 | 5 | 4 |
| Healthy but alarming | 5 | 5 | 5 | 5 |

What remains wrong in the revised rules is the name of the cause. The chosen fix still worked.

## One sentence from AWS explains the drop on the public set

We switched on each correction alone. Public scenarios solved by the old rules, of 26:

| Evidence shown | Solved | Solved with exact cause |
|---|---|---|
| Version 1 | 26 | 26 |
| Only real failure text | **23** | **21** |
| Only real logs | 26 | 26 |
| Only real metric noise | 26 | 26 |
| All of it | 23 | 21 |

The failure text is AWS's `ClientError: Please use an instance type with more memory ...`, unknown to the old rules. On the new private set the effect is smaller: 19 solved without the corrections, 18 with them.

## Do rules survive other wording?

An exploratory test on public scenarios. The wordings were fixed before scoring; the revised rules' author never saw them.

| Failure in other words | Episodes | Old rules solved, before → after | Revised rules, before → after |
|---|---|---|---|
| Host memory, wording from a forum | 25 | 10 → 10 | 25 → 25 |
| Host memory, Python's own error | 25 | 10 → 25 | 25 → 25 |
| Data worker exits | 15 | 0 → 0 | 15 → 15 |
| **GPU memory, other PyTorch wording** | 5 | 5 → **0** | 5 → **0** |
| **Damaged checkpoint, library error** | 10 | 10 → 10 | 10 → **0** |
| Bad record, other tokenizer | 5 | 5 → 5 | 5 → 5 |

**Fixed wording is the real weak point of rules.** When they do not recognise a message, they hand over to a person, which is safe but not a recovery. Each gap needs only a small change to one rule, and covers just one or two scenarios. A language model might need no such change; **we have not tested one**.

## Real evidence: replay of the four pilot cases

Only the first diagnosis and correction are replayed.

| Case | Old rules | Revised rules |
|---|---|---|
| P1 data workers | Wrong | Right |
| P2 memory growth | Wrong | Right |
| P3 hang | Right | Right |
| P4 slow loading | Right | Right |

This is **not** independent proof for the revised rules: they were written after P1 and P2 were known.

## Is the test fair?

| Question | Finding |
|---|---|
| Were rules tuned to the private set? | No. Separate authors wrote rules and scenarios, and neither saw the other's work. We checked their tool calls. Hashes were pushed in `de315fe` before scoring |
| Can the answer be guessed? | Copying the cause of the most similar public case, from the first symptom and settings alone, is right for 3 of 20 |
| Are symptoms ambiguous? | In 12 of 20 scenarios, another scenario with a different answer starts with the same symptom |
| Do responses leak answers? | No scenario name, fault code or forbidden word in any response |
| Is every scenario solvable? | Yes, each has a tested solution on all seeds |
| Is it hard? | **Not very.** Five text checks solve half of the new set |

The scenario author judged by hand that each cause can be identified from the tools. That was not checked by a machine.

## Limitations

- **All authors are AI agents based on the same model.** They may share blind spots, which could favour the rules.
- Both sets of scenarios use mechanisms our simulator already has. **New kinds of failure are not tested.**
- One small model, one training script, one GPU type. P5 to P9 have not run on SageMaker.
- The author of the revised rules tested many self-made variants through the simulator, and learned some scoring limits that way.
- Two known scoring gaps are described in the [fidelity report](phase2b_v2_fidelity.md). No success in the private sets came from the first one.
- The new private set has now been used once. Further tuning needs another set.

## Recommendation

1. **Do not start agent work, SFT or GRPO on this benchmark.** On these 20 scenarios, no recovery is left to gain and only two cause names are.
2. **Finish P5 to P9** when AWS access is back. They test the parts that are still assumed.
3. **If the project continues, change the question** to failures whose wording and code base were never seen. That is where rules showed a gap. Start with a small, cheap test of rules against an existing model, before any training. This needs a new plan and approval.

Numbers: `analysis/phase2b_v2_public.json`, `phase2b_v2_heldout_totals.json`, `phase2b_v2_rewording.json`, `phase2b_replay.json`.
