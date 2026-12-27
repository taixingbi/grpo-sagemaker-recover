# Phase 3: failures in distributed training

The seven families of the brief, plus one that the sources added. This extends the [Phase 0 taxonomy](failure_taxonomy.md) and does not replace it.

## Which families have real evidence?

| Family | Public real evidence | Localized by existing tools? | Cause often ambiguous? |
|---|---|---|---|
| F1 GPU hardware | **Strong**: StepFun, ByteDance, OPT, BLOOM, Llama 3 | Yes | No |
| F2 Collective communication | **Strong as a symptom** in all of them | Yes, with flight recorder or NCCL RAS | **Yes** |
| F3 Network | **Strong**: StepFun, ByteDance, OPT | Mostly | Sometimes |
| F4 Distributed memory | **Weak**: no public incident found with memory per rank | Yes, an out-of-memory error names its rank | No |
| F5 Stragglers | **Moderate**: OPT and BLOOM incidents; papers with closed data | Mostly | **Yes** |
| F6 Distributed checkpoints | **Moderate**: OPT (missing shards, one damaged checkpoint), BLOOM (layout mismatch) | Not applicable | Rarely |
| F7 Cascades | **Moderate**: BLOOM and OPT hangs; papers | Partly | **Yes** |
| F8 Silent corruption (added) | **Moderate**: papers with closed data; alerts in ByteDance | Hard | **Yes** |

**How to read the tables.** "Today" is what existing systems do without a person. "CPU" says whether the mechanism itself can be reproduced with PyTorch and Gloo on CPUs. These are assessments from documentation. **We reproduced none of them in this phase.** Gloo can never validate NCCL, GPU hardware or GPU links.

## F1: GPU hardware

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| GPU failure | Defective device | CUDA error, process ends, peers time out | Xid code, failed DCGM test | Node replaced, job restarted | Replace the node, resume | Job passes the failed step on other nodes; the test fails on the old one | No | Yes |
| Memory (ECC) errors | Bad memory cells | Double-bit error, row remapping pending | ECC counters, Xid | Reset or replace | Reset, then replace if it returns | Counters stay flat under load | No | Yes |
| GPU disappears | Bus, power or driver fault | "GPU is lost", fewer devices | Device count, Xid 79 | Reboot or replace | Reboot, replace | Full count after load | Only the missing device, by hiding it | Yes |
| Process killed by hardware | Any of the above | Signal exit on one rank | Exit code with a GPU event at the same time | Restart | Restart elsewhere | As above | The exit only | Yes |

## F2: Collective communication

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Timeout | Almost anything: a dead, slow or stuck peer, or a link | Timeout on many ranks | Which rank did not arrive, and what it was doing | Abort and restart | Depends on the cause | The cause is removed, and the job passes the same step | Yes, with Gloo | For NCCL behavior |
| Mismatched operations | Code takes different paths per rank | Hang or shape error | Flight recorder: different operations at one position | Restart, which fails again | Fix the code | Same step passes, sequences agree | **Yes** | No |
| Ranks out of step | Uneven data, a skipped step | Hang at the end of an epoch or at evaluation | Step count per rank | Restart | Fix data split or loop | Epoch boundary passes | **Yes** | No |
| Deadlock | Lock, race or wrong order | Busy or idle, no error | Stacks of all ranks | Restart on silence | Fix or avoid the race | Many passes, because it is random | **Yes** | For NCCL-internal ones |

## F3: Network

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Degraded link | Optics, cable, port | Slower steps, retransmissions | Port counters, test between node pairs | Alerts; some replace the node | Exclude the node or link | Speed returns, and the old pair stays slow | Slowed TCP only | Yes, with RDMA |
| Intermittent link | Flapping port | Occasional completion errors | Flap counter at the same time | Retry, restart | Replace the part | No flaps for a long period | Dropped TCP only | Yes, with RDMA |
| Bandwidth limit | Congestion, wrong routing | All nodes slow in one phase | Link use, topology | Little | Change placement | Speed with new placement | Limited TCP only | Yes |
| Uneven communication | Rank placement, topology | Some groups slow | Time per group | Little | Change rank order | Times even out | Partly | Yes |

## F4: Distributed memory

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Out of GPU memory on one rank | Longer batch or extra allocation there | One OOM error, peers time out | The OOM message and memory per rank | Restart, which often fails again | Balance the work, reduce the batch if allowed | Peak below the limit at the same step | A simulated limit only | Yes |
| Uneven memory use | Layer split, uneven experts | One rank near its limit | Peak per rank | None | Change the split | Peaks even out | Partly | Yes |
| Host memory exhausted | Loader workers, caches | Process killed, bus error | Kernel log, memory of the host | Restart | Fewer workers, larger shared memory | Memory stays level | **Yes** | No |
| Uneven activation memory | Sequence lengths, pipeline stage | OOM on some stages | Memory per stage | None | Rebalance, recompute activations | As above | Partly | Yes |

## F5: Stragglers

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Slow worker | CPU contention, bad host | All ranks slow, one waits less | Compute time per rank | Detected by several tools | Exclude the node | Speed returns | **Yes** | No |
| Slow data loading | Storage or CPU | Gaps before each step | Loader time per rank | Partly detected | Cache, more workers | Gaps vanish | **Yes** | No |
| Slow GPU | Heat, power limit, defect | Kernel time high on one GPU | Clock and temperature, comparison test | Detected by several tools | Replace | Speed returns; the test confirms | Artificial delay only | Yes |
| Uneven work | Data or model split | Same roles slow on every node | Time per role, not per node | Little | Change the split | Times even out | **Yes** | Partly |

Uneven work matters. In a ByteDance study, problem workers explain more than half of the slowdown in only 1.7% of slowed jobs ([literature audit](phase3_literature_audit.md)). **Naming a node is then the wrong answer.**

## F6: Distributed checkpoints

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Missing shard | Failed upload, lost node | Load fails or hangs | Shard list against the manifest | None or an error | Restore the shard, else go back | All shards present, hashes match, loss continues | **Yes** | No |
| Mixed versions | Save interrupted between ranks | Load error, or wrong loss without an error | Step number in every shard | Depends on the format | Go back to a complete step | Steps agree, loss continues | **Yes** | No |
| Partial write | Crash or full disk | Cannot read the file | Size, hash | Atomic saves prevent it | Go back, free space | Next save is complete | **Yes** | No |
| Different layout | World size or split changed | Size mismatch | Saved against current layout | Universal checkpoints | Convert, or restore the layout | Loads, loss continues | **Yes** | No |

## F7: Cascades

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| One rank fails, others time out | Any fault on that rank | Hundreds of communication errors | Earliest cause-like error, and the rank that did not arrive | First-error files; NVIDIA Attribution demotes the consequences | Repair the first fault | As for the first fault | **Yes** | For hardware causes |
| Hardware looks like communication | GPU or link fault | NCCL error only | GPU and port events at the same time | Attribution, if the event was recorded | Replace the node | Test fails on the old node | No | Yes |
| Data loading looks like a hang | Worker deadlock or slow storage | Silence, GPUs busy or idle | Loader stacks | Restart on silence | Fix the loader | Many passes | **Yes** | No |
| Several symptoms, one cause | Shared switch, storage or power | Alerts on many nodes | What the nodes share | Little | Repair the shared part | All symptoms stop | Partly | Yes |

BLOOM shows the third case: three hangs at evaluation, two explanations that did not hold, then a deadlock in the data loader.

## F8: Silent corruption (added)

| Mechanism | Root cause | What is seen | Evidence that settles it | Today | Possible actions | Verified when | CPU | Needs real GPUs |
|---|---|---|---|---|---|---|---|---|
| Wrong results without an error | Defective GPU, or a software bug | NaN, loss jump, or nothing | Same input replayed on another device gives another result | Research systems at large companies | Remove the GPU, go back to a clean checkpoint | Replay agrees, loss continues | Injected bit flips only | Yes |

## Common points

- **Communication errors are symptoms.** Phase 0 found this in alerts, and the BLOOM log confirms it.
- **The ambiguous families are F2, F5, F7 and F8.** One symptom fits both infrastructure and user code. ByteRobust reports 21 hangs caused by infrastructure and 5 by user code; for illegal memory access, 21 and 41.
- **A restart is not a verification.** A random fault passes after a restart without being repaired.
