# Phase 2B failure taxonomy

Fifteen failure types for one training job on one GPU, plus healthy runs that look suspicious. This list is specific to our SageMaker workload. The types found in public cluster traces are in [failure_taxonomy.md](failure_taxonomy.md) and are kept separate.

## Status of each type

"Actual" means the failure itself happened. "Imitated" means we produced only its effect.

| ID | Failure | On SageMaker | Locally, CPU | Public scenario |
|---|---|---|---|---|
| F01 | GPU out of memory | **Actual**, 5 of 5 (Phase 2A) | Not possible | Yes |
| F02 | Process killed | **Actual**, 5 of 5 | Actual | Yes |
| F03 | Corrupted checkpoint | **Actual**, 5 of 5 | Actual | Yes |
| F04 | Invalid S3 path | **Actual**, 5 of 5 | Actual (missing file) | Yes |
| F05 | Runtime limit too short | **Actual**, 3 of 5 | Not possible; SageMaker feature | Yes |
| F06 | Host memory exhausted at once | **Actual**, 1 of 1 (pilot P1) | Actual worker kill; the memory kill was done by our harness | Yes |
| F07 | Host memory grows steadily | **Actual**, 1 of 1 (pilot P2) | Actual growth; the kill was done by our harness | No |
| F08 | Training hangs | **Actual**, 1 of 1 (pilot P3) | Actual | Yes |
| F09 | Checkpoints missing | Not run | Actual | No |
| F10 | Checkpoint from another model | Not run | Actual | No |
| F11 | Malformed data | Not run; pilot P6 | Actual, seven variants | Yes |
| F12 | Slow data loading | **Actual**, 1 of 1 (pilot P4) | Actual delay in the loader | No |
| F13 | NaN or infinite loss | Not run; pilot P5 | Actual from damaged weights; **not** from a high learning rate | Yes |
| F14 | Training runs but learns badly | Not run; pilots P7 and P8 | Actual, real 135M model for 60 steps | Yes |
| F15 | Slow compute | Not planned | **Imitated** with a delay | Yes, marked as simulated |
| | Healthy but suspicious | 5 controls (Phase 2A) | Actual controls | Yes, 4 |

**Validated categories: 9 on SageMaker (four of them in one job each), 5 more reproduced locally, 1 only imitated.** Types without a public scenario may or may not appear in the private set.

## Why these failures matter: public evidence

| Source | What it shows | Types |
|---|---|---|
| [Zhang et al., ICSE 2020](https://doi.org/10.1145/3377811.3380362): 4,960 failed deep learning jobs at Microsoft | Path not found 39.4%, GPU out of memory 8.8%, loss NaN 0.5%, CPU out of memory 0.3% | F01, F04, F06, F13 |
| [Jeon et al., ATC 2019](https://www.usenix.org/conference/atc19/presentation/jeon): failures in a Microsoft GPU cluster | Failed attempts: CPU out of memory 12,076, unreadable inputs 9,690, checkpoint errors 1,995, GPU out of memory 487, model diverged 84 | F01, F03, F04, F06, F11, F14 |
| [OPT-175B report](https://arxiv.org/abs/2205.01068) | At least 35 manual restarts; after divergence, a lower learning rate and an earlier checkpoint let the run continue | F02, F13, F14 |
| [Mohan et al., VLDB 2021](https://arxiv.org/abs/2007.06775) | Models spend 10 to 70% of epoch time blocked on I/O when 35% of the data is cached. Mostly image and audio models, not text | F12 |
| [MegaScale, NSDI 2024](https://arxiv.org/abs/2402.15627) | About 0.5% of machines are much slower than the rest; faulty GPUs can hang a whole job | F08, F15 |
| [PyTorch issue 13246](https://github.com/pytorch/pytorch/issues/13246) | Memory of data workers grows until the machine is full | F06, F07 |
| [PyTorch issue 1355](https://github.com/pytorch/pytorch/issues/1355) | Training freezes when data workers are used | F08 |
| AWS: [stopping condition](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html), [checkpoints](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html) | SIGTERM, then 120 seconds before the job ends; a checkpoint deleted in the container is deleted in S3 | F05, F08, F09 |

The two Microsoft studies disagree strongly on host memory (0.3% against the most frequent cause). Frequency depends on the cluster, so our scenario counts must not be read as real-world rates.

**No public evidence found:** F10 has no frequency figure in these sources. We include it because it is easy to cause by editing one setting.

## Details by type

These hold for every type:

- **Recovery is verified** when the job completes all steps, the model artifact is intact, no training data was silently lost, and evaluation loss is within 0.02 of a healthy run of the same length.
- **Expected cloud cost** is an estimate for one failure plus its fix, at $0.736 per hour. A healthy 200-step job costs about $0.09.
- **Tools** are described in [phase2b_tool_interface.md](phase2b_tool_interface.md).

### F01 GPU out of memory
- **Symptoms:** `OutOfMemoryError: CUDA out of memory` within seconds of the first step.
- **Root cause:** the batch needs more than 14.56 GiB.
- **Safe injection:** raise the batch size.
- **Diagnose with:** job status, settings. **Valid recovery:** smaller batch with gradient accumulation, so the effective batch is unchanged.
- **Cost:** $0.15, measured. **Limitation:** we assume memory grows linearly with batch size; pilot P9 tests this.

### F02 Process killed
- **Symptoms:** exit code 137 and no message.
- **Root cause:** SIGKILL from outside the training code.
- **Safe injection:** the process kills itself at a set step.
- **Diagnose with:** status, memory history, last step. **Valid recovery:** restart from the last checkpoint; escalate if it keeps happening.
- **Cost:** $0.16, measured. **Limitation:** looks the same as F06, F07 and a stopped hang unless memory and progress are checked.

### F03 Corrupted checkpoint
- **Symptoms:** `CheckpointError`, or silently wrong weights if hashes are not checked.
- **Root cause:** file content changed after saving.
- **Safe injection:** overwrite bytes in our own checkpoint, same size.
- **Diagnose with:** checkpoint list and verification. **Valid recovery:** an older S3 version, an older checkpoint, or a start from step 0 if none is valid.
- **Cost:** $0.14, measured. **Limitation:** the error exists only because our script writes a manifest of hashes.

### F04 Invalid S3 path
- **Symptoms:** `ValidationException` before a job exists.
- **Root cause:** the path holds no objects, or the role may not read it. AWS uses one message for both.
- **Safe injection:** a wrong prefix in the request.
- **Diagnose with:** settings, data inspection. **Valid recovery:** the intended path. Escalate if it is a permission problem.
- **Cost:** $0.09, measured. **Limitation:** the permission variant was not tested on AWS, because that needs an IAM change.

### F05 Runtime limit too short
- **Symptoms:** `MaxRuntimeExceeded` while loss and speed are normal.
- **Root cause:** the limit is shorter than the healthy workload.
- **Safe injection:** a low limit.
- **Diagnose with:** progress, status. **Valid recovery:** a longer limit and resume.
- **Cost:** $0.22, measured. **Limitation:** SageMaker stops the job about two minutes late.

### F06 Host memory exhausted at once
- **Symptoms:** exit code 137, or `DataLoader worker (pid N) is killed by signal` when only a worker dies.
- **Root cause:** too many data workers for 16 GB.
- **Safe injection:** each worker allocates and touches real memory.
- **Diagnose with:** memory metric, worker setting. **Valid recovery:** fewer workers.
- **Cost:** about $0.16. **Limitation:** which of the two symptoms SageMaker shows is unknown. One-minute metrics may miss the peak.

### F07 Host memory grows steadily
- **Symptoms:** exit code 137 after memory rises for minutes.
- **Root cause:** the program keeps memory it no longer needs.
- **Safe injection:** keep a small block of memory at every step.
- **Diagnose with:** memory history. **Valid recovery:** resume, with checkpoints often enough to gain ground each time. This works around the leak and does not repair it.
- **Cost:** about $0.16. **Limitation:** a real fix needs a code change, which our tools do not allow.

### F08 Training hangs
- **Symptoms:** status stays `InProgress`, no new log lines, GPU idle. Ends in `MaxRuntimeExceeded` if nobody acts.
- **Root cause:** a deadlock or an endless wait.
- **Safe injection:** an endless sleep at a set step.
- **Diagnose with:** seconds since the last log line, GPU use. **Valid recovery:** stop and resume; use no workers if it returns.
- **Cost:** about $0.21. **Limitation:** our hang ignores SIGTERM; other hangs may not.

### F09 Checkpoints missing
- **Symptoms:** none. The script starts from step 0 without an error.
- **Root cause:** checkpoints deleted or never uploaded.
- **Safe injection:** delete our own checkpoints; S3 keeps old versions.
- **Diagnose with:** `fresh_start` in the log, checkpoint list, progress of earlier jobs. **Valid recovery:** restore older versions, or accept the lost steps.
- **Cost:** about $0.18. **Limitation:** the result is correct either way, only slower.

### F10 Checkpoint from another model
- **Symptoms:** `size mismatch for model.embed_tokens.weight`.
- **Root cause:** the model setting changed between jobs.
- **Safe injection:** change the model setting.
- **Diagnose with:** settings of earlier jobs. **Valid recovery:** put the model back.
- **Cost:** about $0.15. **Limitation:** the message comes from PyTorch, so the pilot does not repeat it.

### F11 Malformed data
- **Symptoms:** depends on the record: `DatasetGenerationError`, `ValueError: You need to specify either text or text_target`, or `AttributeError`. Empty answers give **no error**.
- **Root cause:** unusable records.
- **Safe injection:** a changed copy of the training file.
- **Diagnose with:** data inspection. **Valid recovery:** exclude the bad records if they are few, otherwise use a clean copy.
- **Cost:** about $0.15. **Limitation:** messages depend on the library versions.

### F12 Slow data loading
- **Symptoms:** low step rate with an idle GPU; may end in `MaxRuntimeExceeded`.
- **Root cause:** the GPU waits for data.
- **Safe injection:** a delay in the loader.
- **Diagnose with:** step rate and GPU use together. **Valid recovery:** more data workers.
- **Cost:** about $0.21. **Limitation:** a fixed delay is simpler than real storage behaviour, and text training rarely has this problem.

### F13 NaN or infinite loss
- **Symptoms:** `FloatingPointError: non-finite train_loss`.
- **Root cause:** learning rate far too high, or weights already damaged.
- **Safe injection:** a high learning rate, or NaN written into a copy of a checkpoint.
- **Diagnose with:** loss history, settings, a check for finite weights. **Valid recovery:** sane learning rate, starting from undamaged weights.
- **Cost:** about $0.16. **Limitation:** on CPU in 32-bit, learning rates up to 10 gave huge losses but never NaN. **NaN from learning rate in 16-bit is an assumption** until pilot P5.

### F14 Training runs but learns badly
- **Symptoms:** no error. Loss is too high, or suspiciously close to zero.
- **Root cause:** wrong learning rate, shuffled answers or empty answers.
- **Safe injection:** a setting, or a changed copy of the data.
- **Diagnose with:** loss against a healthy run, data statistics. **Valid recovery:** fix the cause and start from step 0.
- **Cost:** about $0.28 with an 800-step control. **Limitation:** needs a healthy reference. Real 60-step evaluation losses: healthy 2.18, learning rate 100 times too low 2.29, shuffled answers 2.41, empty answers 3.63.

### F15 Slow compute
- **Symptoms:** low step rate with a busy GPU.
- **Root cause in reality:** heat, a failing GPU or a noisy host. **We cannot cause these and do not claim to.**
- **Safe injection:** none that is real. The simulator multiplies step time.
- **Diagnose with:** step rate and GPU use together. **Valid recovery:** move to a new instance by restarting.
- **Cost:** none planned. **Limitation:** whether a restart helps is part of the scenario, not a finding.

### Healthy runs that look suspicious
- **Examples:** GPU memory near its limit, a long wait for an instance, a short loss spike.
- **Right action:** leave the job alone. Stopping it counts as harm.
- **Evidence:** healthy Phase 2A jobs used 92% of GPU memory, and one waited 296 seconds for an instance. The loss spike is an assumption.
