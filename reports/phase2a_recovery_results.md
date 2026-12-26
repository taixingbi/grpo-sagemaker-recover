# Phase 2A recovery results

Each valid fault was followed by one predefined recovery action. Method and definitions: [experiment design](phase2a_experiment_design.md).

**The action was chosen with knowledge of the true cause.** These results show that the known fixes work. They say nothing about how well anyone, or any agent, can diagnose the fault.

## Results

| ID | Recovery action | Verified recoveries |
|---|---|---|
| F01 | Batch size 32 back to 8, start again | 5 of 5 |
| F02 | Resume from the last valid checkpoint | 5 of 5 |
| F03 | Restore the previous S3 version of the checkpoint, resume | 5 of 5 |
| F04 | Correct the path, submit again | 5 of 5 |
| F05 | Restore the 1,800-second limit, resume | 3 of 3 |

All 23 recoveries were verified: the job completed, reached every step, resumed from the expected checkpoint, and every file of the final model matched its hash.

- **Eval loss:** the 20 recoveries of F01 to F04 ended within 0.0003 of the control mean of 2.0565. The tolerance fixed in advance was 0.005.
- **F05 has no such comparison.** Its runs have 800 steps and no control of that length exists. Their eval loss was 2.147 to 2.149, above the 200-step runs. More than three passes over the data may have caused overfitting; we did not test this.
- **Unrecoverable cases:** none. **Failed recovery attempts:** none.
- **Human intervention:** none within an episode. The F05 injection itself had to be corrected twice, the second time with the owner's approval.

With 5 of 5, the true success rate could still be as low as 55% (one-sided 95% bound); with 3 of 3, as low as 37%.

## Time to recover

Median seconds, with the range in brackets, from the failure to the first new training progress.

| ID | Controller | Platform start-up | Execution | Total |
|---|---|---|---|---|
| F01 | 32 (28-37) | 332 (322-365) | 18 (17-19) | 378 (372-419) |
| F02 | 32 (25-43) | 355 (326-493) | 36 (31-57) | 424 (408-561) |
| F03 | 26 (23-34) | 346 (328-556) | 24 (24-27) | 399 (379-608) |
| F04 | 1 (1-2) | 347 (330-572) | 18 (18-18) | 366 (349-591) |
| F05 | 30 (27-36) | 527 (349-540) | 24 (22-24) | 587 (398-594) |

- **Controller:** collecting evidence and submitting the recovery job. Most of it is a deliberate wait for late logs.
- **Platform start-up:** waiting for an instance and downloading the image. This is 78% to 97% of the total and does not depend on the fault.
- **Execution:** from the start of `Training` to the first logged step beyond the earlier progress. Steps are logged every 10, so this is approximate.

A better recovery decision cannot shorten the platform part. Any later comparison of agents should report it separately.

## Lost work

| ID | Steps repeated, median (range) | Extra billed time against a control, median (range) |
|---|---|---|
| F01 | 0 (0-0) | 318 s (306-338) |
| F02 | 30 (20-50) | 347 s (322-368) |
| F03 | 0 (0-0) | 246 s (232-272) |
| F04 | 0 (0-0) | 2 s (-4 to 16) |
| F05 | 0 (0-0) | Not compared |

F02 repeats the steps since checkpoint 50. F05 repeats nothing because SIGTERM gave the script time to save.

F03 looks cheap for a reason: its first 150 steps were trained by a control and are not counted in the episode. Its figure should not be ranked against the others.
