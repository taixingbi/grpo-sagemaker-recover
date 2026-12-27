# Phase 3: what existing systems already automate

From official documentation and source code, read on 2026-12-27. **Nothing was run.** "Not verified" means that we could not confirm it.

## Findings

1. **Detection, node replacement and restart are solved products.** Most platforms do them without knowing the cause.
2. **Diagnosis by rules is a product too.** [NVIDIA Attribution](https://developer.nvidia.com/blog/diagnose-distributed-ai-workload-failures-with-nvidia-attribution/) (open source, November 2026) names the failure class, the cause and the responsible node, and says so when the evidence is ambiguous.
3. **LLMs already diagnose failed training jobs** in tools from NVIDIA, AWS and AMD. The idea is not new. Only NVIDIA's Restart Agent has published accuracy, on 79 cases that were also used to tune it ([literature audit](phase3_literature_audit.md)).
4. **Choosing between recovery paths has started.** [Mission Control 2.5](https://developer.nvidia.com/blog/how-nvidia-mission-control-2-5-brings-autonomous-recovery-to-kubernetes/) retries, moves or escalates. NVRx decides between stop and restart.
5. **Automation stops at ambiguous evidence.** Examples are below.

## Who does what

| System | Detect | Recover automatically | Diagnose the cause | Locate | Choose a strategy |
|---|---|---|---|---|---|
| SageMaker Training | Partly | Yes | Partly: GPU or not | Not verified | Partly: reboot or replace |
| SageMaker HyperPod | Yes | Yes | Partly: hardware | Node, partly | Fixed order |
| HyperPod with AWS DevOps Agent or skills | Yes | No, advises | **Yes, LLM** | Partly | Advises |
| torchrun / TorchElastic | Exits only | Yes | First error only | Partly | No |
| PyTorch Flight Recorder | Partly | No | Partly | **Rank** | No |
| torchft | Yes | Yes | No | Replica | No |
| NCCL (RAS, communicator shrink) | Yes | Building blocks only | No | **Rank and GPU** | No |
| DeepSpeed | No | Resume in another layout | No | No | No |
| Megatron-LM with NVRx | Yes | Yes | No | Slow rank, partly | No |
| NVRx Restart Agent, experimental | After failure | Stop is opt-in | **Yes, rules and LLM** | Partly | Stop or restart |
| NVIDIA Attribution | After failure | No | **Yes, rules** | **Node** | No |
| DCGM and the Xid catalog | Yes | Partly | Partly: hardware | GPU | Lookup table |
| NVSentinel | Yes | Yes, opt-in | Partly: hardware | Node | Reset or reboot |
| [NVIDIA Recovery](https://github.com/dsx-ai-factory/NVIDIA-Recovery), Slurm | Yes | Yes, opt-in | Calls NVIDIA Attribution | Node, partly | Requeue, exclude node, stop repeats |
| Mission Control 2.5 | Yes | Yes | Partly | Node, GPU | **Yes**, method not disclosed |
| Kubernetes and Node Problem Detector | Yes | Yes | No | Node, partly | Rules written by users |
| Kubeflow Trainer | Not verified | Not verified | Not verified | Not verified | Not verified |
| Ray Train | Yes | Yes | No | No, collects evidence | Partly |
| Google GKE and Pathways | Yes | Yes | Partly: TPU | Partly | Partly |
| Azure AKS | Yes | Yes | Partly: GPU | Node, partly | Fixed order |
| AMD MaxText-Slurm skills | Partly | No | **Yes, LLM** | Partly | No |

The cells are our judgment from the documentation.

## Recovery is not diagnosis

- **SageMaker** repairs a cluster after a GPU failure and restarts the job, [up to 10 times](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints-cluster-repair.html). It does not explain why.
- **torchrun** [restarts all workers](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html) whatever the cause. It reports the error with the earliest time, which need not be the cause.
- **NVRx** says of its in-job restart: "It does not repair bad data, incompatible checkpoints, persistent storage outages, or deterministic training errors" ([guide](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/source/fault_tolerance/usage_guide.rst)).
- **Mission Control**: "The workload doesn't wait for root-cause analysis before recovery begins."

This is often sensible. If most faults go away with a restart on healthy nodes, knowing the cause adds little to that decision.

## Where automation stops

| Gap | Source | Strength of evidence |
|---|---|---|
| Combining NCCL status, stacks, flight recorder and GPU state into one culprit is a manual procedure in Ray: the error "doesn't attribute the hang to a specific rank" | [Ray](https://docs.ray.io/en/latest/train/user-guides/nccl-hang-detection.html) | Strong |
| Jobs that stay busy without progress are missed: "Default detection can't catch a job that keeps its GPUs busy" | [HyperPod](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-resiliency-slurm-hang-detection.html) | Strong |
| Several faults at once, or missing metrics, weaken the diagnosis | [AMD](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html) | Stated, not measured |
| Stopping a job automatically is not proven safe: the corpus "cannot establish fleet-wide accuracy or false-STOP safety" | [NVRx](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/design/attribution/restart_agent/STATUS.md) | Strong |
| Restart limits repeat the same action whatever the cause | torchrun, HyperPod operator, NVRx | Strong, partly addressed by NVRx and Mission Control |
| No verified recovery after an action chosen for the cause | None found | Weak: we may have missed it |

## Consequences for this project

- **Any LLM must be compared with** NVIDIA Attribution, flight recorder analysis and the Xid table, not only with B3.
- **NVIDIA's split is worth copying:** the LLM extracts evidence, and fixed rules decide.
- **NVRx publishes** a design of 34 fault injection experiments and flight recorder dumps for 16 ranks with expected outputs. A future experiment should reuse them. It needs Slurm and GPUs.
- **CPU only:** torchrun restarts, first-error files, `monitored_barrier` and, since PyTorch 2.14, flight recorder with Gloo can be studied without GPUs. Gloo writes no dump by itself on failure. We read this in the source and did not test it.

**Not verified:** CoreWeave (login needed), Kubeflow Trainer's failure policies, NVRx in-process restart. DeepSpeed's elasticity module is absent from version 0.20 on; we found no explanation.
