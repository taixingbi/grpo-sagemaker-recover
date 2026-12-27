# Phase 2B dataset audit

All episodes here are **simulated**. The measured SageMaker data is the [Phase 2A dataset](phase2a_dataset_audit.md) and is unchanged.

## Contents

| Path in `datasets/phase2b/` | Contents | Rows |
|---|---|---|
| `observations.jsonl` | What the operator sees first | 90 |
| `labels/` | True causes, scenario name, fault settings | 90 |
| `trajectories/` | Every tool call and answer, for three rule policies | 270 |
| `outcomes/` | Verified results and costs | 270 |

3 MB in total, 18 public scenarios with 5 seeds. Parts are joined by a random-looking episode code. The private set has 60 episodes and stays in `private/`, which Git ignores.

Fault settings are stored with the labels, in a separate file from the observations. The public scenario definitions, with settings, are in `recovery_env/scenarios_dev.json`.

## Splits

Public and private sets are split by **scenario and by the mechanism that causes the failure**, never by seed. Some private scenarios share a cause name with a public one but reach it differently.

## Leakage checks

| Check | Result |
|---|---|
| Words such as "inject", "scenario", "simulated" or fault codes in anything the operator sees | None in 270 public and 180 private trajectories |
| Job names or settings that reveal the fault | None found; names are neutral |
| Verdict shown to the operator | No |
| Private scenario names in public files | Tested before each push |
| Files changed after freezing | Tested by hash |

## Remaining risks

1. **The simulator's code is public and contains every mechanism.** An author or model that reads it can work out what the private set could contain. The blind rules were therefore written in a separate folder without that source. Future tests must do the same.
2. **The private set has now been used once.** Results on it are published as totals. It should not be used to tune anything, and a new set is needed for any later claim.
3. **The private set exists only on one computer.** It is not backed up.
4. **Public labels are for development only.** A model trained on public data may have seen them.
5. **One author** made scenarios, simulator and scoring.

## Suitability

| Use | Suitable? |
|---|---|
| Testing tools and rules | Yes |
| Comparing recovery policies | Limited: good rules already reach the ceiling |
| SFT or GRPO training | **No.** 18 scenarios, clean signals, and no room above rules |
| Claims about real failure rates | No |

## Phase 2A spending ledger

The brief asked for an audit. All 53 submissions have one reservation and one settlement. No bill is missing and no job was submitted twice. Five entries of zero are requests that AWS rejected on purpose (F04). AWS lists 51 project jobs: 48 from Phase 2A and 3 from Phase 1.

**One bug found and fixed:** if AWS had returned no billed time, the ledger would have recorded $0. AWS documents that this field can be absent for failed jobs. The ledger now keeps the full reservation and marks it as an estimate. It never happened in Phase 2A, so past costs are unchanged.
