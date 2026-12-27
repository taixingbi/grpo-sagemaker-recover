# Phase 2B rule baseline audit

**Question:** is the benchmark hard enough that a learned agent could beat good rules?

**Answer: no.** Rules written by an author who never saw the private scenarios solve 11 of 12 of them on every seed, and 59 of 60 episodes.

## Results

A scenario counts as solved only if all five seeds succeed.

| Policy | Public, 18 | Private, 12 | 95% interval, private | Exact causes, private | Wrongly claimed success, private |
|---|---|---|---|---|---|
| Always escalate | 0 | 2 | 5 to 45% | 17% | 0% |
| Always restart | 4 | 1 | 2 to 35% | 17% | 70% |
| Five text checks from Phase 2A | 13 | 6 | 25 to 75% | 25% | 17% |
| **Blind rules** | **18** | **11** | **65 to 99%** | **82%** | **0%** |
| Informed rules (upper bound) | 18 | 12 | 76 to 100% | 100% | 0% |

- **Blind rules** (444 lines): written by a separate AI agent from the tool definitions and public scenarios. It tuned on the public set, so 18 of 18 is not evidence. It was scored on the private set once and was not changed afterwards.
- **Informed rules** (250 lines): written by the author of the scenarios, who knew every fault. This shows that each scenario can be solved. It is not a fair competitor.

## What the scenarios demand

| Property | Finding |
|---|---|
| Several sources of evidence | Needed for ambiguous cases. The informed rules consult 4 to 6 kinds on every public scenario |
| Diagnosis in sequence | Needed for compound faults, where the second appears only after the first is fixed or its settings are checked |
| Feedback from recovery | Rarely needed. 2 of 18 public and 1 of 12 private scenarios took the informed rules more than one new job |
| Changing the plan | Needed when a fault returns; a counter in the rules is enough |
| Knowing when to stop | Needed for healthy runs and for cases without a fix |

First symptoms shared by several causes, public set:

| Symptom | Possible causes |
|---|---|
| Job still running | Healthy, hang, slow compute, wrong data |
| Exit code 137 | Outside kill, host memory |
| `MaxRuntimeExceeded` | Short limit, hang |
| `CheckpointError` | Corruption, with or without a GPU memory problem behind it |
| Request rejected | Wrong path, with or without a GPU memory problem behind it |

## Where simple rules fail

The five text checks solve every public single, compound and benign scenario. They fail on:

- **Silent faults without an error message:** wrong data runs to the end and is reported as success.
- **Messages they do not know:** NaN loss and malformed records.
- **Exit code 137 from host memory:** they restart, and it dies again.
- **Checkpoints without a backup.**

They sometimes recover for the wrong reason. In 22% of public episodes they name a false cause, for example a short limit when the job hung.

## Where the blind rules fail

11 of 60 private episodes were not perfect:

- **One failure:** they stopped a healthy job after misreading a harmless slowdown.
- **Ten incomplete diagnoses,** from two scenarios: the run recovered, but only one of two causes was named.

They also use slightly more compute than the informed rules: $0.18 against $0.13 per private episode.

## Can we trust this result?

| Concern | Effect on the conclusion |
|---|---|
| Only 12 private scenarios | The blind success rate could be as low as 65% |
| The simulator is cleaner than reality | Real logs could be harder for rules. **The largest open question** |
| The tool definitions list all 17 causes | This told the blind author what to prepare for. A model agent would get the same list |
| The blind author also tested variants it built from public field names, and learned one field name from a loader error | More preparation than 18 scenarios alone. It saw neither private scenarios nor simulator source. It reported this itself |
| The blind author was a capable AI model | This makes the rules strong and cheap: it took about seven minutes. It is what a real team could do too |
| One blind author | Another could do better or worse |

Two outside facts point the same way. The Microsoft cluster study [classified all but 4.2% of failures](https://www.usenix.org/conference/atc19/presentation/jeon) with about 230 text rules. And in Phase 2A, five rules identified every valid episode.

## Conclusion

The scenarios are harder than Phase 2A: the old rules drop from all episodes to half of the private scenarios. But better rules close that gap almost completely. At most one private scenario is left for an agent to gain, which twelve scenarios cannot measure. We did not make scenarios harder afterwards to change this.
