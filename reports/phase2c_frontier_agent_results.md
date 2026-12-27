# Phase 2C: results of the LLM agent

**The frontier agent was evaluated, and it ties with the strongest rules: 59 of 62 private scenarios each.** Difference 0 points, 95% interval −10 to +9, exact McNemar p = 1.0. All simulated.

## Setup

| | |
|---|---|
| Model | `claude-opus-5-6`, effort medium |
| Interface | Claude Code CLI 2.1.358, signed in with the owner's existing subscription. No API key, no purchase, paid overage was off |
| Tools | The 22 tools of the environment over MCP; no other tool, empty working directory |
| Prompt, tool schemas | `recovery_env/agent.py`; hashes `52ef7a56b9be4c78` and `e560a33efc00481f` in `freeze_2c.json` |
| Temperature | Cannot be set in this interface |
| Limits | As for the rules: 60 calls, 5 new jobs, 4 simulated hours, $1.50 simulated |
| Runs | 28 development incidents, then 124 private ones (62 scenarios, seeds 0 and 1). No failure of the program, none repeated |

The prompt was written once and not tuned. The agent never saw scenario files, labels or solutions.

## Development pilot

28 of 28 solved on one seed; 27 with exact causes. B3 also solves all 28. This set is public, and B3 was built on it.

## Private set

| | Opus 5.6 | B3 generic rules | B2 revised rules |
|---|---|---|---|
| **Scenarios solved** | **59 (87 to 98%)** | **59 (87 to 98%)** | 38 (49 to 72%) |
| Verified recovery | 95% | 90% | 41% |
| Exact root causes | 98% | 91% | 50% |
| Success with exact causes | 94% | 91% | 50% |
| Healthy jobs left alone | 100% | 100% | 82% |
| Correct hand-over | 96% | 100% | 100% |
| False success claims | 3.2% | 1.6% | 0% |
| Diagnostic calls per incident | 12.5 | 16.1 | 8.2 |
| Recovery calls per incident | 4.0 | 4.8 | 3.3 |
| New jobs per incident | 0.82 | 0.91 | 0.82 |
| Runs with a refused call | 59% | 13% | 7% |
| Estimated job cost per incident, simulated | $0.10 | $0.11 | $0.09 |

| Track | Opus 5.6 | B3 | B2 | Scenarios |
|---|---|---|---|---|
| G1 messages | 10 | 9 | 7 | 10 |
| G2 new mechanisms | 13 | 13 | 5 | 14 |
| G3 incomplete observations | 8 | 9 | 6 | 9 |
| G4 conflicting signals | 9 | 8 | 8 | 9 |
| G5 several steps | 10 | 11 | 7 | 11 |
| G6 other environment | 9 | 9 | 5 | 9 |

Single tracks are too small for conclusions.

- **G2 and G5 together**: agent 23, B3 24 of 25. Difference −4 points, interval −23 to +12.
- **Without the seven questionable scenarios**: 53 of 55 each.
- Most refused calls are one harmless mistake: the agent put a sentence where `close_incident` accepts only `recovered` or `healthy`. The tool description did not list the two words. It corrected itself each time.

## Added after scoring, not used for the decision

- **Against B2** the agent is 34 points better (interval 21 to 51). B2 was frozen before the new settings existed; the agent needed only their descriptions.
- **Hidden minimum length.** All four false claims come from two scenarios in which the agent shortened the sequences more than a minimum that no tool shows. It said so openly in its closing text. If any shorter length counted, the agent would solve 61 and B3 59: a difference of 3 points, interval −3 to +10. The conclusion stays the same.

## Exploratory: a much cheaper model

`claude-haiku-5-5` with the same prompt and tools, untrained: **56 of 62** (81 to 96%), exact causes 98%, but 8.1% false success claims and 9% of healthy runs disturbed. It is weakest on G6, with 5 of 9.

## Time and cost per incident

| | Opus 5.6 | Haiku 5.5 | B3 |
|---|---|---|---|
| Decision time, median (longest) | 24 s (69 s) | 17 s (40 s) | about 3 ms |
| Turns | 19 | 16 | |
| Input tokens, mostly cached | 118,000 | 158,000 | |
| Output tokens | 2,100 | 3,500 | |
| List price | $0.19 | $0.006 | $0 |

The private Opus runs would have cost $23.80 at list price, the development pilot $5.10, Haiku $0.80. Nothing was billed; the runs used the subscription's allowance. Decision time is small next to the 6 to 10 minutes a job needs to start.

## Reproduce

```
AGENT_CLAUDE=<Claude Code 2.1.358 or later> .venv-train/bin/python scripts/phase2c_agent.py --dev      # about 2 minutes
.venv-train/bin/python scripts/phase2c_benchmark.py --dev
```

Any program that speaks MCP can take the agent's place: `python -m recovery_env.agent serve FILE ID SEED OUT`.
