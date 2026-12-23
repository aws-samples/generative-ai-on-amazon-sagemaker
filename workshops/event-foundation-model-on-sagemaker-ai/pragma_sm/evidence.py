"""Readable experiment evidence: per-job timings, warm pool reuse, and recovery."""
from __future__ import annotations

import pandas as pd

from . import settings as S

_PHASES = {"Starting": "provisioning", "Pending": "waiting for capacity", "Downloading": "downloading image/data",
           "Training": "training", "Uploading": "saving artifacts"}


def job_summary(name: str) -> dict:
    """Training job summary: phases (s), warm pool, billed time."""
    sm = S.session().client("sagemaker")
    d = sm.describe_training_job(TrainingJobName=name)
    row = {"job": name, "instance": f'{d["ResourceConfig"]["InstanceCount"]} x {d["ResourceConfig"]["InstanceType"]}',
           "status": d["TrainingJobStatus"]}
    for t in d.get("SecondaryStatusTransitions", []):
        if t["Status"] in _PHASES and t.get("EndTime"):
            col = f'{_PHASES[t["Status"]]} (s)'
            row[col] = row.get(col, 0) + round((t["EndTime"] - t["StartTime"]).total_seconds())
    msgs = " ".join(t.get("StatusMessage", "") for t in d.get("SecondaryStatusTransitions", []))
    row["warm pool reused"] = "matching resource for reuse" in msgs
    row["billable (s)"] = d.get("BillableTimeInSeconds")
    if d.get("FailureReason"):
        row["failure"] = d["FailureReason"][:80]
    return row


def jobs_table(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame([job_summary(n) for n in names]).fillna("")


def latest_jobs(prefix: str, n: int = 2) -> list[str]:
    sm = S.session().client("sagemaker")
    names = [j["TrainingJobName"] for page in sm.get_paginator("list_training_jobs").paginate(
        NameContains=prefix, SortBy="CreationTime", SortOrder="Descending") for j in page["TrainingJobSummaries"]
        if j["TrainingJobStatus"] in ("Completed", "Failed", "InProgress")]
    return names[:n][::-1]


def recovery_gap(run_id: str, metric: str = "train/loss") -> dict:
    """Largest gap without metrics in the run = time training was stalled by the failure."""
    import mlflow

    mlflow.set_tracking_uri(S.mlflow_app_arn())
    h = sorted(mlflow.MlflowClient().get_metric_history(run_id, metric), key=lambda m: m.timestamp)
    if len(h) < 2:
        return {}
    gaps = [(h[i + 1].timestamp - h[i].timestamp, h[i], h[i + 1]) for i in range(len(h) - 1)]
    g, before, after = max(gaps, key=lambda x: x[0])
    return {"last step logged before failure": before.step, "first step logged after resume": after.step,
            "time not training (s)": round(g / 1000),
            "note": "includes re-provisioning the cluster (see 'waiting for capacity' in the jobs table)"}
