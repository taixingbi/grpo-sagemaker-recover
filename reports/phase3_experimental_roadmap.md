# Phase 3: proposed experiments

**Nothing here has started.** Each stage needs the owner's approval, and each has a condition that ends the work. All costs are estimates.

## The next step: an evidence inventory

**Question:** how many real incidents were undecided by rules although the evidence to decide was there?

If there are few, a better reasoner has nothing to win, and the project should stop.

1. Take the roughly 92 incidents from the OPT-175B, BLOOM, BigScience 13B, M4 and GLM-130B logbooks.
2. For each, a person separates what was visible **before** the diagnosis from what was learned later.
3. Two people independently mark: is the cause supported by later facts? Was the visible evidence enough?
4. Write the rules down and fix them before applying them. Mark each incident as solved, wrong or undecided.
5. Count the incidents that rules leave wrong or undecided although the evidence was enough.

| Result | Then |
|---|---|
| **Fewer than 20** | **Stop.** Not enough cases to detect even a large difference |
| 20 or more | Go to stage E with these incidents |
| The two people disagree on more than a quarter | Stop, the labels are not reliable |

With 20 incidents, a success rate of 50% has a 95% interval of about 30 to 70%. That can only show large effects.

**Cost:** no money and no GPU. About 23 hours for each person at 15 minutes per incident. **People must do this**: the first count was made by a language model, and an LLM should not write the answers for a test of LLMs.

**Known weakness:** the logbooks are public and old, so a model may remember them. Ask each model for the cause without the evidence first, and set aside the incidents it already knows.

## Stages

| Stage | Purpose | Needs | Time on machines | Cost | Stop if |
|---|---|---|---|---|---|
| **A. Public data** | Inventory above | Two people | None | $0 | Fewer than 20 useful incidents |
| **B. CPU validation** | Check that flight recorder analysis and simple rules find mismatches, missing ranks, slow ranks and damaged checkpoints with Gloo | This Mac | 2 to 4 h | $0 | Rules name the culprit in every case, which we expect. Then use these cases only as controls |
| **C. One node, several GPUs** | Same faults with real NCCL, plus memory errors and slow GPUs | 4 GPUs | 20 h | $113 on EC2, about $142 on SageMaker | Symptoms do not match stage B or published cases |
| **D. Two nodes** | Network faults, node loss, restart | 2 nodes with 4 GPUs each | 20 h, 40 node-hours | $227 on EC2, about $284 on SageMaker | Existing tools name the cause in at least 90% of cases |
| **D+. Fast network** | Real RDMA and NVLink behavior | 2 nodes with 8 A100 each | 10 h, 20 node-hours | $439 on EC2 | As D |
| **E. Rules against LLM** | The main question | Cases from A, C and D | 120 runs per model | About $25 to $75 per model at list price | See below |
| **F. Small model** | Is a cheap model enough? | 1 GPU | 10 h | $10 | It matches the large model: no training needed |
| **G. SFT, then GRPO** | Only if E and F leave a gap | 4 GPUs | 40 h | $227 on EC2 | SFT closes the gap: no GRPO |

**A to F without D+ costs about $375 to $425 on EC2 with one model.** The parts are $113, $227, $25 to $75 and $10.

### How the costs were estimated

- **Prices:** EC2 on demand, us-east-1, published 2026-12-24: g5.12xlarge $5.672, g5.xlarge $1.006, p4d.24xlarge $21.96 per hour. Storage and transfer are not included.
- **SageMaker** is EC2 plus 25%, the ratio for g5.12xlarge in a price file from 2023. **Check the current price first.**
- **Stage C:** 12 mechanisms, 5 repeats, 15 minutes each, plus 5 h of setup. **Stage D:** 8 mechanisms, 5 repeats, 20 minutes, plus about 7 h.
- **Stage E:** 60 cases, two seeds. Phase 2C cost $0.19 per run at list price. Longer logs could triple that.
- **Not checked:** quotas for these instances. New accounts often have none.

### Rules for stage E

- **Opponents:** NVIDIA Attribution where its inputs exist, flight recorder analysis, the Xid table, tuned generic rules, and always guessing the most common answer.
- **Fresh cases.** Never the 62 private scenarios of Phase 2C, which are used up.
- **Measure** exact cause, abstention, wrong confident answers, and wasted GPU hours.
- **Register before scoring:** at least 15 points better than the best rules, with an interval above zero, and no more wrong confident answers. This is the threshold of Phase 2C.

## What CPU experiments can show

| Can | Cannot |
|---|---|
| Mismatched operations, missing and slow ranks | How NCCL fails or times out |
| Races in data loading | GPU memory, ECC and Xid errors |
| Missing, mixed or damaged checkpoint parts | NVLink, RDMA, link flaps |
| Restarts with torchrun | Behavior at thousands of ranks |

PyTorch 2.14 and later can attach the flight recorder to Gloo, and its analyzer accepts Gloo. Gloo writes no dump by itself on failure, so the test must trigger it. **We read this in the source and did not run it.**

## Conditions for the infrastructure

- **AWS is suspended.** Stages C, D and G cannot run there until the owner confirms that access is restored. P5 to P9 stay pending.
- **The local GPU machines are off limits** under the current rules. Stages C and F would need new permission.
