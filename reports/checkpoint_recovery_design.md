# Checkpoint and recovery design

## How it works

1. Every `save_steps` steps (50), the trainer writes `/opt/ml/checkpoints/checkpoint-N`.
2. A callback then writes `integrity.json` with the size and SHA-256 of every file. It is written last and atomically, so **a checkpoint without a manifest is incomplete.**
3. SageMaker copies the directory to `runs/<run-id>/checkpoints/` in the background.
4. A new attempt of the same run uses the same S3 prefix. SageMaker downloads it before the script starts.
5. The script verifies checkpoints from newest to oldest and resumes from the first valid one.
6. If checkpoints exist but none is valid, the job fails with `CheckpointError`. It does not restart from zero, because that would hide lost work.

On SIGTERM the script saves at the next step and exits with 143. SageMaker allows 120 seconds.

## What is preserved

| State | Preserved |
|---|---|
| Model weights (float32), optimizer, learning-rate schedule | Yes |
| Step, epoch and position in the data | Yes. The position is restored by skipping batches |
| Random number generators | Yes |
| Mixed-precision loss scale | Yes |
| Code, data and configuration | Not in the checkpoint. The input content hash and job metadata identify them |

## Verification levels

| Check | Where | Detects |
|---|---|---|
| Names and sizes against the manifest | `scripts/sm.py checkpoints`, on S3 without downloading | Missing or partial uploads |
| SHA-256 of every file | Inside the job, before resuming | Any corruption |
| SHA-256 of the final model | `scripts/sm.py verify-model` | Damaged artifact |

A valid hash proves the file is what was written. It does not prove the training state is *healthy*: a checkpoint saved after divergence still verifies. Phase 2 needs a quality check as well.

## When recovery can fail

| Situation | Behavior |
|---|---|
| Failure before the first checkpoint | Starts from step 0; at most 50 steps lost |
| Job ends during an upload | Partial checkpoint is rejected; the previous one is used |
| Both retained checkpoints damaged | Explicit failure. Older S3 versions can be restored within 7 days |
| Checkpoint saved after NaN or divergence | Not detected by hashes |
| Code or `max_steps` changed between attempts | The schedule or data order may differ. Not detected yet |
| Different GPU type or package version | Loads, but results need not match exactly |
| SIGKILL or instance loss | No final save; resumes from the last complete checkpoint |

`training_args.bin` and `optimizer.pt` are Python pickle files. Load checkpoints only from our own bucket.

## Validation

| Test | Result |
|---|---|
| Resume from step 2 of 6, compared with an uninterrupted run (CPU, tiny model) | Same losses and **bit-identical** final weights |
| Newest checkpoint corrupted | Rejected; resumed from the older one |
| Only an incomplete checkpoint | Explicit failure |
| SIGTERM during training | Valid checkpoint, exit code 143, no model written |

Results on SageMaker are in [validation_results.md](validation_results.md). Exact equality is expected only on the same hardware and software; GPU runs may differ slightly.
