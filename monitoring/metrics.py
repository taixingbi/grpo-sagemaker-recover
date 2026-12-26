"""CloudWatch instance metrics for a training job."""
from __future__ import annotations

from monitoring.aws import pages

NAMESPACE = "/aws/sagemaker/TrainingJobs"
INSTANCE_METRICS = ("CPUUtilization", "MemoryUtilization", "DiskUtilization", "GPUUtilization", "GPUMemoryUtilization")


def instance_metrics(cw, job: str, start, end, *, host: str = "algo-1", period: int = 60) -> dict[str, list]:
    """One series of [timestamp, value] per metric. Missing metrics give empty lists."""
    queries = [{"Id": f"m{i}", "MetricStat": {"Metric": {"Namespace": NAMESPACE, "MetricName": m, "Dimensions": [{"Name": "Host", "Value": f"{job}/{host}"}]},
                                              "Period": period, "Stat": "Average"}} for i, m in enumerate(INSTANCE_METRICS)]
    out: dict[str, list] = {m: [] for m in INSTANCE_METRICS}
    for r in pages(cw, "get_metric_data", "MetricDataResults", MetricDataQueries=queries, StartTime=start, EndTime=end, ScanBy="TimestampAscending"):
        out[INSTANCE_METRICS[int(r["Id"][1:])]] += [[t.isoformat(), v] for t, v in zip(r["Timestamps"], r["Values"])]
    return out
