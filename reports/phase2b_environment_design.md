# Phase 2B environment design

`recovery_env` is a program that behaves like one training project on SageMaker. An operator (rules now, possibly a model later) calls tools, time passes, jobs run and fail. Nothing maps an action to a stored answer: logs, metrics, status and checkpoints all follow from the settings, the stored files and the active faults.

```
settings + stored files + faults → simulated job → status, logs, metrics, checkpoints
        ↑                                                       ↓
   recovery tools ←──────────── operator ←──────────── diagnostic tools
```

| File | Job |
|---|---|
| `world.py` | Simulates jobs and storage |
| `env.py` | Tools, limits, scoring |
| `tools.py` | Tool names, arguments and AWS mapping, shared with the real backend |
| `sagemaker.py` | The same tools on real AWS; **never run against AWS** |
| `scenarios.py`, `scenarios_dev.json` | Scenario loading, public scenarios |
| `evaluate.py` | Metrics |

One episode takes milliseconds on a laptop CPU.

## Where each behaviour comes from

| Basis | Behaviour |
|---|---|
| **Measured on SageMaker** | Start-up and download times, 0.38 s per step, 7.2 s per checkpoint, two-minute delay at the runtime limit, memory at batch 8, loss up to step 800, error texts for F01 to F05 |
| **Reproduced locally** with the real script | Error texts for F09 to F11, exit code 137 for kills and hangs, silent restart from step 0, size of the loss change for bad data and bad learning rates |
| **Simulated** | All job runs in the benchmark, all timing in episodes, slow compute |
| **Unverified assumptions** | GPU memory linear in batch size; NaN above a learning rate of 0.2; the host kills at 96% memory; how fast bad data harms the model; how fast damage heals; loss after step 800; tool delays |

Each constant in `world.py` carries one of the marks [M], [L] or [A].

## Does it agree with SageMaker?

We replayed the six Phase 2A scenarios in the simulator (`scripts/validate_env.py`).

| Compared with 28 real episodes | Result |
|---|---|
| Kind of failure | Same in 6 of 6 |
| Recovered by the known fix | Same in 6 of 6 |
| Resume point | Same, or within the measured range, in 6 of 6 |
| Billed time | Median within about 6% |

**This is weak evidence.** The constants came from the same runs. Nothing beyond F01 to F05 has been compared with SageMaker, so **we do not claim that the simulator represents SageMaker for the other ten types.**

## Main weakness

Simulated signals are cleaner than real ones: one job, one script, structured logs, no unrelated warnings, and a healthy reference is always supplied. This favours rules, and also any other method. How much it matters is unknown.
