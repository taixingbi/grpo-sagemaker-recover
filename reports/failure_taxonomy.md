# Failure taxonomy

Built from the two datasets only. The label-by-label mapping is in `analysis/category_mapping.csv`; a test checks that every source label is mapped exactly once.

## Evidence levels

| Level | Meaning | Where it applies |
|---|---|---|
| **Observed symptom** | A monitor or log reported it | All 73 ByteDance alert types |
| **Operator-attributed cause** | The source assigns a component or fault. This is the closest available to "confirmed", but the method is undocumented and many descriptions are themselves symptoms ("Link Down") | 310 StepFun faults |
| **Inferred cause** | Our reading of an alert name or a statistical association | All ByteDance category assignments |
| **Unknown cause** | The source says unknown or gives nothing | 254 StepFun faults; all 144 ByteDance faulty nodes |

The remaining 20 StepFun records are operational actions, not faults with a cause. **No record in either dataset has an independently verifiable confirmed root cause.** ByteDance's `faulty` label confirms *where*, not *why*.

## Categories

ByteDance counts are jobs with at least one alert (of 98). StepFun counts are faults (of 584). They are not comparable.

| Category | ByteDance (symptom) | StepFun (attributed) | Typical evidence | Support |
|---|---|---|---|---|
| GPU hardware | 56 | 158 | Double-bit ECC, row remapping, PCIe link width, GPU lost | Strong |
| Network | 75 | 70 | RDMA link flap or poor signal, NIC down, cable link down | Strong |
| Distributed communication | 55 | - | NCCL error, watchdog stuck, barrier wait, gRPC timeout | Strong as a symptom, not as a cause |
| Power and cooling | - | 59 | Power supply failure, fan speed critical | Strong, one source |
| Software process | 29 | - | Python OS error, Ray error, segfault, dataloader error | Moderate |
| Host OS and tools | 40 | 10 | Blocked task, kernel panic, SSH unreachable, kubelet | Moderate |
| Storage | 15 | 4 | HDFS IOPS error, ext4 fsck, read-only filesystem | Weak |
| GPU runtime | 13 | - | CUDA device assert, core dump, XID 31, blocked nvidia-smi | Weak |
| Numerical or silent corruption | 10 | 1 (filed under GPU hardware) | NaN loss, SDC detector | Weak |
| Host hardware | - | 10 | Motherboard, CPU, riser card | Weak |
| Stress-test failure | - | 97 | Node failed a stress test; component not given | Detection method, cause unknown |
| Operational action | - | 20 | Taken offline for change, test or troubleshooting | Not a failure cause |
| Unclassified | 41 | 156 | `failed_to_forward`, `mariana_error`, "Unknown Error" | Unknown |

`clear_notice` (7 ByteDance jobs) holds messages such as `nic_down_clear` that report recovery. It is not a failure category.

## Requested categories left out

| Category | Reason |
|---|---|
| Resource exhaustion | No out-of-memory or disk-full label in either dataset. `qp_num_overload` (1 job) is too little. |
| Training configuration failure | No label identifies one. |
| Checkpoint failure | No checkpoint label. Storage is kept, without checkpoints. |

These are common concerns in practice, but adding them needs evidence from elsewhere.

## Judgment calls

- **Distributed communication is separate from network.** Its alerts can come from a dead peer, a hang, or a bad link. It should be treated as a symptom layer above the others.
- **XID 31** is placed in GPU runtime because it signals a GPU memory page fault, which application code often causes. Hardware can also cause it.
- **NaN loss** is grouped with silent corruption because both corrupt values. Learning rate or data problems can also cause it.
- **`failed_to_forward` and `mariana_*`** are undefined in the documentation, so they stay unclassified rather than guessed.
