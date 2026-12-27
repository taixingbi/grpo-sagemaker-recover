# Phase 2C: what the simulator was checked against

**Nothing in this phase was measured on SageMaker.** The new mechanisms are plausible, partly reproduced locally, and unverified on real jobs.

## Checks

| Check | Result |
|---|---|
| v3 against v2 on 26 old scenarios, three rule sets | Same episodes. Six runs per scenario before release, three in the tests |
| Every development scenario solved by its own solution, 3 seeds | 28 of 28 |
| Scenarios whose right answer is a hand-over accept it | Yes |
| Naming the right cause without a verified run | Counts as a false claim, never as a success |
| Invalid calls | Refused, counted, change nothing |
| Agent interface against a direct call, three incidents | Same calls, same verdict |

## Error texts

| Source | Texts |
|---|---|
| Local: provoked on CPU with the installed libraries | Missing `bitsandbytes`, missing `flash_attn`, unknown scheduler or optimizer name, token out of range (CPU wording), no space left on device, two precisions at once |
| Documented: PyTorch source, AWS re:Post and AWS guides | CUDA device-side assertion, driver too old, CapacityError, InternalServerError, `ExecuteUserScriptError` |
| Measured on SageMaker in earlier phases | GPU memory, checkpoint, exit code 137, host memory |

## Real training script on CPU against the simulator

`scripts/phase2c_local_runs.py`, 6 seconds, results in `analysis/phase2c_local_runs.json`.

| Fault | Error type | Phase | Text | Log order |
|---|---|---|---|---|
| Unknown scheduler name | same | same | same | the real script logs its `data` line first |
| Missing package | same | same | same | same |
| No space left | same | same | same | same |
| Token ids out of range | CPU raises `IndexError`, a GPU the CUDA assertion | same | not comparable | same |

## Not validated

- How SageMaker reports any of the new faults: the wrapping of the text, the delay of logs, the disk metric.
- Whether a job really fails with these images and drivers. Image names, versions and package lists are illustrative.
- **Disk size on `ml.g4dn.xlarge`.** This type has a local NVMe disk, so changing `volume_gb` may not work there as simulated. This matters for all disk scenarios.
- Memory and speed of other models, lengths, precisions and GPUs. These follow simple scaling assumptions, marked `[A]` in the code.
- P5 to P9 of the earlier pilot.
