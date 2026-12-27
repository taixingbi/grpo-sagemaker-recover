# Scenario format, Phase 2C

A scenario is one JSON object. It lists only what differs from a healthy project: SmolLM2-135M, 800 steps, batch 8, length 512, fp16, one `ml.g4dn.xlarge`. The engine is `recovery_env/v3.py` on top of `v2.py`, `env.py` and `world.py`. Everything is simulated.

```json
{"id": "...", "track": "G2", "mechanism": "disk-full", "title": "...", "evidence": "local | documented | assumed | measured",
 "truth": {"causes": ["disk_full"], "resolution": "recover"},
 "config": {"volume_gb": 30}, "mechanisms": {}, "observe": {}, "solution": [["update_training_configuration", {"changes": {"volume_gb": 60}}], ["restart_training_job"], ["wait"], ["close_incident", {"root_causes": ["disk_full"], "resolution": "recovered"}]]}
```

`id`, `title`, `mechanism`, `truth` and `solution` are never shown to a policy. Job names are random.

## truth

| Field | Meaning |
|---|---|
| `causes` | From `CAUSES` in `tools.py` and `v3.py`. Empty for a healthy run |
| `resolution` | `recover`, `healthy` or `escalate` |
| `also_accepted` | Other cause lists that the evidence cannot rule out |
| `escalation_accepted` | `true` if handing over is also right, for example when evidence stays missing. Counted apart from recovery |
| `max_jobs_before_escalation` | New jobs allowed before a correct hand-over (default 1) |
| `must_keep` | Settings the final job must have. Default: the first `model` and `max_length`. `{"max_length": {"min": 1024}}` sets a lower bound |

## history

Default `[{}]`: one job that has ended. Several entries are earlier jobs of the same run, the last one is the incident. Fields: `config` (settings from this job on), `observe_after_seconds` (the incident is assigned while the job runs), `operator_stop`, `then` (damage to checkpoints: `{"op": "corrupt|partial|delete|purge|purge_old", "steps": "latest|all|[50]"}`). Mechanisms count attempts from the first history job.

## mechanisms

From v1 and v2, each with optional `attempts`: `slow_start {seconds}`, `worker_memory {gb_per_worker, ramp_steps}`, `host_leak {gb_per_step, only_with_workers}`, `hang {step, after, only_with_workers}`, `slow_loading {seconds_per_batch, from_step, to_step}`, `slow_compute {factor}`, `kill {step | after_seconds}`, `loss_spike {step, size}`, `slow_saving {seconds}`, `role_cannot_read: "<uri>"`, `memory_plateau {gb, ramp_steps}`, `log_noise {lines: [{text, step}]}`.

New: `slow_init {seconds}` (healthy work before the first step, GPU idle), `disk {used_gb}` (default 18), and `rules`, a list of

```json
{"when": {"optimizer": "adamw_bnb_8bit", "lacks_package": "bitsandbytes"}, "at": {"phase": "model"},
 "fail": {"error_type": "ImportError", "message": "...", "raised_as": "...", "trace": "...", "lines": ["earlier log lines"], "phase": "train", "reason": "overrides FailureReason", "exit_code": 1}}
```

- **`when`**, all must hold: a setting equal to a value or in a list, or `{"above": n}`, `{"below": n}`, `{"not": [..]}`; `attempts: [1]`; `lacks_package`; `resumed: true`; `checkpoint_differs: "<setting>"` and `checkpoint_is: {..}` (settings the resumed checkpoint was made with); `product_above: [["batch_size", "max_length"], 4096]`; `any: [..]`.
- **`at`**: `phase` is `provision`, `container`, `import`, `resume`, `load_inputs`, `model`, `train` (default; `step`, `after_steps`, `exact`), `save` (`number`), `evaluate` or `upload`. A rule strikes only if the job gets there; the earliest failure wins.
- **Effect**, one of: `fail`; `nan: true` (loss and weights are NaN from then on); `loss {step, train, eval}` (completes, but worse); `mechanism {..}` (switches on an older mechanism, such as `hang`); `lines [{text, step}]` (messages only).
- Without `error_type` the script reports nothing itself, as in a crash of the container. `{step}`, `{job}` and `{setting}` are filled in.

Laws that always hold: GPU memory follows model, batch, length, precision and gradient checkpointing; a checkpoint needs 1.62 GB (135M; 2.7 times that for 360M, 3.7 times for Qwen 0.5B), and `save_total_limit` + 1 of them must fit in `volume_gb` beside what is already used.

## observe: the view, not the world

`logs {delay_seconds, lose_last_seconds, drop: [regex], reword: [[regex, text]], cut_at, no_metrics}`, `metrics {delay_seconds, missing: [names], show: {name: value}}`, `status {stale_seconds}`, `reason {text}` (replaces the FailureReason of a failed job), `checkpoints {names_only}`, `tool_errors [{tool, calls: [1, 2], error}]`. The first four take `attempts`. Progress and metrics are read from the logs, so late logs delay them too.

## Other fields

`platform {instance_type, device, gpu_gb, host_gb, speed, usd_per_hour, driver_supports_cuda}`, `images`, `options` (allowed values of a setting), `model_facts`, `denied` (permissions the role lacks, as text), `datasets`, `limits`, `api_rejects_first`. Any number may be `{"range": [a, b]}`, drawn once per seed.

## Rules for authors

1. The evidence an engineer would have must be reachable with the tools, or escalation must be accepted.
2. Error texts are real ones. Say where they come from in `evidence`.
3. Nothing visible may name the answer beyond what a real system would print.
4. `solution` must succeed on every seed. A scenario that a blind restart solves needs a reason to exist.
