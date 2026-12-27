# Phase 3: literature audit

Search date 2026-12-27.

**How it was done.** Language model agents searched, opened and summarized the sources. Most papers were read in part: the abstract plus passages on results and limits. We then checked the quotes that decide the outcome against the source text. Numbers in different papers use different tasks and labels, so **do not compare them with each other**. Production systems are in the [automation analysis](phase3_existing_automation_analysis.md).

## Findings

1. **An LLM agent that diagnoses failed training jobs is not a new idea.** Research systems exist since 2024. NVIDIA, AWS and AMD offer tools.
2. **SFT and GRPO were already tested on GPU training failures** ([arXiv 2611.07639](https://arxiv.org/abs/2611.07639)). SFT gave almost all the gain. GRPO after SFT added 0.22 points of 100, not distinguishable from zero. The tasks were synthetic, and answered in one turn.
3. **Finding the bad node is largely solved for those who can instrument the job.** From logs alone it is not: L4 reaches 65.8%.
4. **Confirming the cause of ambiguous failures is still manual work**, according to several large operators. Such failures are few but expensive.
5. **No paper that we read reports how often an automatic recovery decision was wrong.** That is a gap in measurement. It does not show that the decisions are bad.
6. **LLMs are rarely compared with strong rules.** Where they are, rules often do well.

## 1. How training jobs fail

| Work | Failures | Inputs | Recovery and automation | Evaluation | Remaining limits |
|---|---|---|---|---|---|
| [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), Llama Team (Meta), 2024, arXiv | GPU, memory, network, host, software, corruption | Flight recorder, internal tools | Automatic restart | One run, 16K GPUs, 54 days: 419 unexpected interruptions, about 78% hardware, 3 needed significant manual work, 1.7% unknown | Slow nodes are "hard to detect" |
| [Training LLMs with Fault Tolerant HSDP on 100,000 GPUs](https://arxiv.org/abs/2602.00277), Salpekar et al. (Meta), 2026, arXiv | Hangs, NaN, node loss | Collective traces | Rebuilds only the failed replica | The hang tool names the right server in 97.8% of cases | Explaining 37 interruptions from NaN or corruption took "several hours to multiple days" |
| [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680), Kokolis et al. (Meta), HPCA 2025 | Hardware | Scheduler, health checks | Requeue, removal of bad nodes | Two production clusters | "Many hardware failures are unattributed" |
| [Characterization of Large Language Model Development in the Datacenter](https://arxiv.org/abs/2403.07648), Hu et al. (Shanghai AI Laboratory), NSDI 2024 | Infrastructure, framework, scripts | Logs | Rules, then an LLM; automatic restart | Six months of production; manual work down "around 90%" | "Not a rigorous assessment"; no accuracy |
| [L4: Diagnosing Large-scale LLM Training Failures via Automated Log Analysis](https://arxiv.org/abs/2503.20263), Jiang et al. (CUHK, Huawei Cloud), FSE Companion 2025 | 428 production failures | Logs compared across jobs, nodes and time | None, ranks suspects | Node top 1: 65.8%, earliest error 47.3%, most errors 36.7% | Diagnosis took 34.7 hours on average (2023 to 2024); 46.1% cannot be diagnosed from logs alone |
| [Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs](https://arxiv.org/abs/2503.11901), Cui et al. (UIUC), 2025 | GPU errors | Xid, scheduler logs | None | Production cluster, not only LLMs | No training symptoms |

## 2. Finding the node or rank

| Work | Failures | Inputs | Recovery and automation | Evaluation | Remaining limits |
|---|---|---|---|---|---|
| [Reflex: Event-Driven Automated Fault Localization for Large-Scale LLM Training](https://doi.org/10.1145/3803437.3805245), Ding et al. (SJTU, ByteDance), FSE Companion 2026. **Abstract only** | All | Alert events | Names faulty nodes | 2,943 failures; F1 0.88 in use, 1.6 s | Label method unverified; the released trace is weaker than its inputs seem to be |
| [Robust LLM Training Infrastructure at ByteDance](https://arxiv.org/abs/2509.16293) (ByteRobust), Wan et al., SOSP 2025 | Crashes, hangs, slowdowns, NaN | Health checks, logs, stacks | **Fixed order of actions**: evict, retry, roll back, replay | Production, 778,135 jobs | Same symptom, two origins: hangs 21 infrastructure and 5 user code. Avoids finding the exact cause |
| [Minder: Faulty Machine Detection for Large-scale Distributed Model Training](https://arxiv.org/abs/2411.01791), Deng et al. (Tsinghua, ByteDance), NSDI 2025 | Faulty machine | Metrics each second | None | 150 production faults, labels confirmed by hand: precision 0.904, recall 0.883 | Names a machine, not a cause |
| [Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training](https://arxiv.org/abs/2509.03018), Deng et al. (CUHK, ByteDance), SOSP 2025 | Collective communication | Traces inside NCCL | None | Production and injection: cause within 20 s in 60% of cases | "Deeper root causes" need other tools or people |
| [CCL-D: A High-Precision Diagnostic System for Slow and Hang Anomalies in Large-Scale Model Training](https://arxiv.org/abs/2605.04478), Gu et al. (UCAS, Ant Group), PPoPP 2026 | Slow and hung operations | Counters across layers | None | One year, 4,000 GPUs: hangs from 47 h to 6 min | Few cases; known anomalies |
| [FLARE: Anomaly Diagnostics for Divergent LLM Training in GPU Clusters of Thousand-Plus Scale](https://www.usenix.org/system/files/nsdi26-cui.pdf), Cui et al. (SJTU, Ant Group), NSDI 2026 | Hangs, slowdowns | Tracing, GPU registers | Sends to a team | 9 true and 2 false regressions | Needs history |
| [Enhancing Large-Scale AI Training Efficiency: The C4 Solution for Real-Time Anomaly Detection and Communication Optimization](https://arxiv.org/abs/2406.04594), Dong et al. (Alibaba), HPCA 2025 | Node and link faults | Collective statistics | Isolates the node, restarts | Error downtime from 31.19% to 1.16%, before and after | Cause deferred to offline work |
| [Evolution of Aegis: Fault Diagnosis for AI Model Training Service in Production](https://www.usenix.org/system/files/nsdi25-dong.pdf), Dong et al. (Alibaba Cloud), NSDI 2025 | Service failures | Logs, probes | Isolates, restarts | One year; runtime diagnosis from 77% to "close 100%" | No accuracy or false alarm rate found |
| [SCOUT: Symmetric Consensus Outlier Detection for Failure Localization in LLM Pre-Training](https://arxiv.org/abs/2608.11034), Wang, 2026, arXiv | Corruption, slow rank | Comparison of equal ranks | Picks a clean checkpoint | Injection on at most 16 GPUs | Accuracy at scale not measured |

## 3. Slow training

| Work | Failures | Inputs | Recovery and automation | Evaluation | Remaining limits |
|---|---|---|---|---|---|
| [Holmes: Localizing Irregularities in LLM Training with Mega-scale GPU Clusters](https://www.usenix.org/system/files/nsdi25-yao.pdf), Yao et al. (Fudan, Tencent), NSDI 2025 | Slow steps | Operator logs | None | Simulation: 97.2% at 2,048 GPUs, 88.2% at 8,192 | Slowdowns depend "on human experience" |
| [Greyhound: Hunting Fail-Slows in Hybrid-Parallel Training at Scale](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf), Wu et al. (HKUST, Alibaba), ATC 2025 | Slow nodes | Step times | **Rebalances work automatically** | 498 of 499 jobs correct | Mostly small jobs |
| [Eroica: Online Performance Troubleshooting for Large-scale Model Training](https://www.usenix.org/system/files/nsdi26-guan-yu.pdf), Guan et al. (Alibaba), NSDI 2026 | Slow training | Profiles of the whole cluster | None | Cause found for 78 of 80 hard issues | An AI model on its output is right "only in a subset of cases" |
| [Understanding Stragglers in Large Model Training Using What-if Analysis](https://arxiv.org/abs/2505.05713), Lin et al. (NYU, ByteDance), OSDI 2025 | Stragglers | Traces of 3,079 jobs | Alerts | Problem workers explain over half the slowdown in only 1.7% of slowed jobs | The cause "requires manual examination" |
| [ARGUS: Production-Scale Tracing and Performance Diagnosis for over 10,000-GPU Clusters](https://arxiv.org/abs/2606.20374), Zhou et al. (Tencent), 2026, arXiv | Slow training | Continuous tracing | None | Six months, five case studies | Confirming the cause "still relies on engineer expertise" |
| [MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training](https://arxiv.org/abs/2612.11421), Ao et al. (MiniMax), 2026, arXiv | Slow training | Dependency graph of all ranks | None | Two incidents, plus injection | Very few incidents |
| [SuperBench: Improving Cloud AI Infrastructure Reliability with Proactive Validation](https://arxiv.org/abs/2402.06194), Xiong et al. (Microsoft), ATC 2024 | Bad nodes before a job | Benchmarks | Removes nodes | Flags 10.36% of nodes | Cannot cover all workloads |

## 4. Silent corruption and numerical bugs

| Work | Failures | Inputs | Recovery and automation | Evaluation | Remaining limits |
|---|---|---|---|---|---|
| [Safeguarding LLM Training at Scale: Online SDC Detection and Insights from 35 Million GPU Hours](https://www.usenix.org/system/files/osdi26-lei.pdf), called AEGIS, Lei et al. (Tsinghua, ByteDance), OSDI 2026 | Silent corruption | Checksums | Isolates the GPU | 18 incidents in 35 million GPU hours | "Cannot completely rule out" missed cases |
| [SDCs in the Wild: Characterizing and Diagnosing SDC-defective GPUs in Production LLM Training](https://www.usenix.org/system/files/osdi26-zheng.pdf), Zheng et al. (SJTU, ByteDance), OSDI 2026 | Silent corruption | Exact replay | Removes the replica | 40 incidents, from days to under one hour | Needs a healthy reference |
| [OpGuard: Bitwise Alignment for Precise and General Debugging of Production LLM Training](https://www.usenix.org/system/files/osdi26-zhou-ziming.pdf), Zhou et al. (Michigan, ByteDance), OSDI 2026 | Numerical bugs | Comparison of two runs | None | 20 production bugs | Needs a comparable run |
| [Understanding Silent Data Corruption in LLM Training](https://arxiv.org/abs/2502.12340), Ma et al. (Harvard, AWS), ACL 2025 | Silent corruption | Unhealthy nodes | None | Small changes, easy to miss | Short runs |

Several of the best results came from better instruments or exact replay, not from better reasoning about the same signals.

## 5. Checkpoints, recovery and elastic training

These assume that the failure is known. None diagnoses a cause.

| Work | Recovery | Evaluation | Remaining limits |
|---|---|---|---|
| [MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://arxiv.org/abs/2402.15627), Jiang et al. (ByteDance), 2024 | Heartbeats, automatic restart | Production: over 90% of faults handled automatically | The rest needs people |
| [Gemini: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints](https://cdn.amazon.science/29/31/6523473f48e4af52252bac56ef51/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints.pdf), Wang et al. (Rice, AWS), SOSP 2023 | Checkpoints in the memory of peers | Recovery over 13 times faster | Node loss only |
| [CheckFreq: Frequent, Fine-Grained DNN Checkpointing](https://www.usenix.org/system/files/fast21-mohan.pdf), Mohan et al. (UT Austin, Microsoft), FAST 2021 | Frequent checkpoints | Recovery from hours to seconds | Before LLM scale |
| [ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development](https://arxiv.org/abs/2407.20143), Wan et al. (HKU, ByteDance), NSDI 2025 | Loads in another layout | Stalls 54 times shorter on average | Saving and loading only |
| [Unicron: Economizing Self-Healing LLM Training at Scale](https://arxiv.org/abs/2401.00134), He et al. (Alibaba), 2023, arXiv | **Chooses retry, restart or reconfigure by severity and cost** | 128 GPUs, injected and simulated | A policy without learning; a baseline for task C |
| [ReCycle: Resilient Training of Large DNNs using Pipeline Adaptation](https://arxiv.org/abs/2405.14009), Gandhi et al. (Stanford), SOSP 2024 | Moves work to peers | Up to 1.46 times faster than Oobleck | Prototype |
| [Bamboo: Making Preemptible Instances Resilient for Affordable Training of Large DNNs](https://www.usenix.org/system/files/nsdi23-thorpe.pdf), Thorpe et al. (UCLA), NSDI 2023 | Redundant computation | 3.7 times the throughput of checkpoints | Spot interruptions |
| [FFTrainer: Fast Failover in Large-Language Model Training with Almost-Free State Management](https://arxiv.org/abs/2512.03644), Zhao et al. (Tsinghua), 2025, arXiv | Checkpoint every step | Recovery up to 98% shorter, 128 GPUs | Node loss only |
| [FailBench: Evaluating Fault Tolerance Across Distributed Training Architectures](https://arxiv.org/abs/2610.07688), Aljbab and Barrak, 2026, arXiv | Compares 8 mechanisms | 8 GPUs, 142 combinations: "no mechanism is universally best" | No slow or silent faults |

## 6. LLM and learned methods for training failures

| Work | Failures and inputs | Recovery | Evaluation | Compared with strong rules? | Remaining limits |
|---|---|---|---|---|---|
| **NVRx Restart Agent**, NVIDIA, 2026, open source ([status](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/main/docs/design/attribution/restart_agent/STATUS.md)) | One log with all ranks; 38 categories | **Stop or restart** | 79 labelled cases: 94.9 to 100% in an unmerged change ([#390](https://github.com/NVIDIA/nvidia-resiliency-ext/pull/390)), 89.9 to 100% with revised labels ([#411](https://github.com/NVIDIA/nvidia-resiliency-ext/pull/411)) | An older rule version: 74.7% | Tuned on the same cases. "Not production-qualified". 74.7% may equal always restarting (our inference) |
| [TSGuard: Automated User-Centric Incident Diagnosis for AI Workloads in the Cloud](https://arxiv.org/abs/2506.01481), Yang et al. (CUHK, Microsoft), FSE 2026 | User reports and test results | None, called a risk | One year of Azure incidents: micro F1 0.854 | **No** | One provider |
| [Semantic-Aware Scheduling for GPU Clusters with Large Language Models](https://arxiv.org/abs/2510.03334) (SchedMate), Wang et al. (SJTU, Shanghai AI Lab), 2025, arXiv | Logs | Fixed steps for infrastructure faults | 300 failed jobs: F1 about 68, FastText 43 | **No** | Correct recovery not reported in what we read |
| [Enhancing Cluster Resilience: LLM-agent Based Autonomous Intelligent Cluster Diagnosis System and Evaluation Framework](https://arxiv.org/abs/2411.05349), Shi et al. (BAAI), 2024, arXiv | Logs, metrics, commands | Scripts | 150 written questions, best score 1.0 | **No** | Too easy |
| [SIGMA: An AI-Empowered Training Stack on Early-Life Hardware](https://arxiv.org/abs/2512.13488), Microsoft Research, 2025, arXiv | Metrics, logs | Rules in production | **Rules** cut recovery from 2.52 h to 0.16 h | Not compared | The LLM part was not used online |
| [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484), MiniMax, 2026, arXiv | Flight recorder, graph | None | No numbers for its agent | **No** | - |
| [Leveraging Agents to Debug NCCL Watchdog Timeouts](https://atscaleconference.com/leveraging-agents-to-debug-nccl-watchdog-timeouts/), Liu et al. (Meta), 2026, talk | Flight recorder, code | A person decides | No numbers | **No** | Rules find what differs; the agent explains why |
| [Measuring the Marginal Value of Verifier-Based RL Beyond Supervised Fine-Tuning](https://arxiv.org/abs/2611.07639), Sagtani and Garg, 2026, arXiv | 1,877 synthetic tasks, 30 types | None | 3B model: untrained 0.309, SFT 0.828, SFT and GRPO 0.830, GRPO alone 0.325 | A keyword rule reached 1.000 before leaks were removed, 0.296 after | One model, one seed. Its code link returned 404 on 2026-12-27 |
| [GPUAlert: A Zero-Instrumentation Process-Boundary Monitor for Diagnosing GPU Training-Job Failures](https://arxiv.org/abs/2607.01409), Agarwal and Ekbal (IIT Patna), 2026, arXiv | Error text of one node | None | **15 rules**: macro-F1 0.997 on 474 logs | It is the rules | Clear error messages only |

## 7. LLM agents in general cloud operations

| Work | Result that matters here |
|---|---|
| [SRE-Marathon: A Continuous, Change-Driven Benchmark for Autonomous Site Reliability Agents](https://arxiv.org/abs/2609.33023), Tian et al., 2026 | A runbook without an LLM scores 33.5. **One LLM setup beats it** (41.3), and that one uses a rule engine. Inexpensive models only |
| [Rethinking the Evaluation of Microservice RCA with a Fault Propagation-Aware Benchmark](https://arxiv.org/abs/2510.04711), Fang et al., 2025 | A simple threshold rule matches or beats published methods on several benchmarks |
| [AIOpsLab: A Holistic Framework to Evaluate AI Agents for Enabling Autonomous Clouds](https://arxiv.org/abs/2501.06706), Chen et al., 2025 | LLM agents beat generic conventional methods. No tuned rules |
| [Automatic Root Cause Analysis via Large Language Models for Cloud Incidents](https://arxiv.org/abs/2305.15778) (RCACopilot), Chen et al., 2023 | Micro F1 0.766 against 0.076 for FastText, a weak baseline |
| [OpenRCA](https://proceedings.iclr.cc/paper_files/paper/2025/file/d29b8d53678015079e1d245c023e49d2-Paper-Conference.pdf), Xu et al., ICLR 2025 | Best agent of its time solves 11.34% of 335 failures |
| [ITBench: Evaluating AI Agents across Diverse Real-World IT Automation Tasks](https://arxiv.org/abs/2502.05352), Jha et al., 2025 | Diagnosis 13.81%, repair 11.43% with GPT-4o |
| [SREGym: A Live Benchmark for AI SRE Agents with High-Fidelity Failure Scenarios](https://arxiv.org/abs/2605.07161), Clark et al., 2026 | Best agent 60.7%, and 53.7% with noise. **Noise hurts** |
| [How Far Can Root Cause Analysis Go on Real-World Telemetry Data?](https://arxiv.org/abs/2607.13548), Gopal and Krishnan, 2026 | Added domain rules raise an agent from 14.10 to 35.90 |
| [AOI: Turning Failed Trajectories into Training Signals for Autonomous Cloud Diagnosis](https://arxiv.org/abs/2603.03378), Yang et al., 2026 | GRPO: 33.7% to 42.9% overall, but localization fell and repair stayed level |
| [Reasoning Language Models for Root Cause Analysis in 5G Wireless Networks](https://arxiv.org/abs/2507.21974), Sana et al. (Huawei), 2025 | SFT 19.6%, RL 19.8%, **both 80.4%**. RL can matter in other fields |

## 8. What we did not find

These are limits of our search, not proof that nothing exists.

1. A public benchmark of real or injected multi-node training failures with verified recovery.
2. A comparison of an LLM with strong rules on fresh training failures.
3. A score for recovery choices beyond stop or restart that includes the cost of wrong actions.
4. A controlled test of missing or contradicting evidence in training diagnosis. [StallRelay](https://arxiv.org/abs/2612.27823) already treats missing evidence with rules.
5. SFT or GRPO for recovery in several steps in this field.

**These could close soon.** NVIDIA has an open proposal for an evaluation tool ([#374](https://github.com/NVIDIA/nvidia-resiliency-ext/pull/374)), and [GC-Bench](https://huggingface.co/datasets/vessl/GpuClusterBench) appeared on 2026-12-10.

## 9. Not verified

- The full text of Reflex.
- Venues of some papers come from an index, not from the paper itself.
- Whether data exist for L4, TSGuard and the 79 NVRx cases.
- Chinese-language sources were not searched. Requests to arXiv were limited, so some papers of 2026 are probably missing.
- Most evidence comes from a few companies: ByteDance, Alibaba, Meta, NVIDIA.
