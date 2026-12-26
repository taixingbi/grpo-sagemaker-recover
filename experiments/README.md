# Experiments

`scripts/sm.py collect <job>` writes one directory per job here: metadata, failure evidence, logs, events, instance metrics and checkpoint status. These directories are ignored by Git, because raw logs may contain account details. Reviewed summaries go in `reports/`.
