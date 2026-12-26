# Phase 0 summary

Completed 2026-12-25. Local CPU only; no AWS resources, Terraform, agent or training.

## Findings

1. **Both datasets are usable and openly licensed,** and they answer different questions. ByteDance shows alerts during 98 jobs that each had a faulty node; StepFun shows 584 node faults over 345 days.
2. **Hardware leads the attributed faults.** StepFun attributes 51% to hardware, led by GPUs (27% of all faults). Network and GPU-hardware alerts are also the most widespread categories in ByteDance.
3. **Alerts rarely identify the faulty node.** 75% of ByteDance's faulty nodes raised no alert, and in 66 of 98 jobs no faulty node did.
4. **Communication errors are symptoms.** NCCL, barrier and timeout alerts occur in 55 jobs but point to the faulty node no better than chance. GPU-hardware and software-process alerts do slightly better, on small counts.
5. **Causes are often unknown.** 43.5% of StepFun faults say "Unknown Error"; ByteDance gives no causes.
6. **Repaired nodes often fail again.** 52% of repeat faults began within 7 days of the previous repair.
7. **The faults that dominate the data are the hardest to reproduce on SageMaker.** Seven scenarios are directly reproducible, mostly software and process faults. Four more need simulation. Physical GPU, power and host faults are not reproducible.
8. **GRPO is conditionally feasible** on injected faults with a local training environment. The public data has no actions or outcomes to learn recovery from.

## Limitations

- The Reflex paper's full text was not accessible (HTTP 403), so ByteDance's labelling method and alert definitions are unverified.
- Alert categories are our inference from alert names.
- ByteDance jobs overlap heavily in nodes and include no healthy controls. No failure rate can be derived.
- StepFun does not say which faults affected training.
- Out-of-memory, checkpoint and configuration failures have no evidence in either dataset.
- SageMaker behavior and costs come from documentation and assumed run times, not experiments.

## Recommendations

**Proceed to Phase 1, with a narrowed claim.** Finding 7 matters most for the paper: experiments on SageMaker will mainly cover software and process faults, plus *effects* that resemble hardware loss. They should not be presented as recovery from real hardware faults.

1. Read the Reflex paper in a browser and update the audit with its labelling method.
2. In Phase 1, build one small training job with checkpoint and resume, a runtime limit and a budget alarm.
3. In Phase 2, start with four scenarios: rank hang, rank killed, NaN loss, and transient versus persistent process crash. Add no-fault controls and corrupt-checkpoint tests.
4. Compare every later agent with SageMaker's built-in recovery and with simple rules.
5. Decide on GRPO only after the rule-based baseline shows headroom.

## Decisions for you

- Is the narrowed claim acceptable, or is real hardware-fault coverage essential? The latter would need a different platform or a data partner.
- What is the budget for Phase 2? The 11 scenarios at 30 repeats are estimated at $250.
