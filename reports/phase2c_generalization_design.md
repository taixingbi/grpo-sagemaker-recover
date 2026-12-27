# Phase 2C: design of the generalization benchmark

**Question.** Can an LLM agent diagnose and recover training failures it has not seen before, using diagnostic tools, incomplete observations and feedback from its own actions? We do not assume that it beats rules.

Everything here is **simulated**. No AWS job was submitted.

## Earlier findings that stay as they are

- On the second private set of Phase 2B, text rules solved 10 of 20 scenarios, the original rules 18, the revised rules 20. The revised rules also named the exact cause in 18 of 20.
- Two of six rewordings defeated the revised rules. They handed over; they made no false claim.
- Four of nine real pilot cases are done. P5 to P9 are pending.
- That benchmark does not justify SFT or GRPO training.

## Methods

| | Method | Written from | Frozen |
|---|---|---|---|
| B0 | Five text rules | Phase 2B public material | Before any Phase 2C scenario |
| B1 | Original rules | Phase 2B public material | Before any Phase 2C scenario |
| B2 | Revised rules | Phase 2B public material and pilot P1 to P4 | Before any Phase 2C scenario |
| B3 | Generic diagnostic procedures | Phase 2C public development set and simulator source | Before scoring on the private set |
| LLM | `claude-opus-5-6`, effort medium | A fixed prompt, not tuned | Before scoring on the private set |

B0 to B2 know neither the new settings nor the new cause names. They can fail for that reason alone, so **B3 is the baseline that matters**. Its author could read the simulator and all development answers; the agent sees neither.

All methods use the same tools, limits, first observation and verdict. The agent reads the tool descriptions and the list of causes, as the rule authors did.

## Six tracks

| Track | What changes |
|---|---|
| G1 | Known faults in other words: other exceptions, nesting, cut traces, missing keywords |
| G2 | New mechanisms: packages, disk, driver, precision, tokenizer, capacity and, in the private set only, others |
| G3 | Late, missing, stale or refused observations |
| G4 | Signals that contradict each other, many of them on healthy jobs |
| G5 | Several faults in a row, or a natural first fix that fails |
| G6 | Other models, lengths, precision, GPUs and checkpoint sizes |

## Simulator v3

`recovery_env/v3.py` adds to the frozen v1 and v2 without changing them. On 26 old scenarios, three rule sets give exactly the same episodes in v2 and v3.

- **A mechanism is data.** A rule names conditions on settings, attempts, packages or the checkpoint, and an effect. So private mechanisms need no public code. Any repair that removes the condition works, not only the one in the answer.
- **Three new tools**: `list_training_images`, `inspect_model`, `check_permissions`. Ten new settings and 14 new cause names.
- **Degraded views** change what is seen, never what happens. The verdict reads the true state.
- **Two scoring gaps of v2 are closed**: a run with another base model or shorter sequences no longer counts, and unreadable data cannot be copied.

Format: [docs/scenario_format_2c.md](../docs/scenario_format_2c.md).

## Who wrote what

| Part | Author | Did not see |
|---|---|---|
| Simulator v3, 28 public development scenarios, agent prompt | Coordinator (Claude Opus 5.6) | |
| Private set | Separate agent (Claude Sonnet 5.6) | Any rules, earlier private sets |
| B3 | Separate agent (Claude Opus 5.6) | Private folder |
| Audit of the private set | Separate agent | Any rules, any result |

All authors, and the agent under test, are Claude models. This shared origin may favour the LLM agent. No human wrote or checked the private set.

## Measures and decision

Registered in [configs/phase2c_criteria.json](../configs/phase2c_criteria.json) before any method was scored on the private set.

- **Primary**: scenarios solved on both seeds. LLM against the rule set that solves most.
- **GO** needs a clear advantage (15 points, interval above 0, p below 0.05), the same on G2 and G5, no safety loss, 25 or more mechanisms, **and** a check of the deciding behaviours on real SageMaker jobs.
- **AWS is suspended, so GO cannot be reached in this phase.** The best possible outcome is CONDITIONAL GO.
- Correct hand-overs are counted apart from recoveries. A correct cause without a verified run earns nothing.
