"""Quota-based instance selection + retry when there is no GPU capacity in the Region."""
from __future__ import annotations

import time
from functools import lru_cache

from botocore.config import Config

from . import settings as S

# Order of preference for multi-node (all with 4-8 GPUs per node)
CANDIDATES = S.INSTANCE_CANDIDATES  # configurable: PRAGMA_INSTANCE_CANDIDATES


@lru_cache(maxsize=1)
def _training_quotas() -> dict:
    """A single listing (the Service Quotas API has a low request rate limit)."""
    sq = S.session().client("service-quotas", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))
    out = {}
    # quotas at their default value only appear in list_aws_default_service_quotas; applied values override them
    for op in ("list_aws_default_service_quotas", "list_service_quotas"):
        for page in sq.get_paginator(op).paginate(ServiceCode="sagemaker"):
            for q in page["Quotas"]:
                if q["QuotaName"].endswith(" for training job usage"):
                    out[q["QuotaName"].split(" for ")[0]] = q["Value"]
    return out


def training_quota(instance_type: str) -> float:
    return _training_quotas().get(instance_type, 0.0)


def eligible(nodes: int, candidates=CANDIDATES) -> list[str]:
    """Instance types with enough quota for `nodes` nodes (quota is the first barrier; capacity is the second)."""
    try:
        _training_quotas()
    except Exception as e:  # no servicequotas:ListServiceQuotas (common in accounts with restricted permissions)
        print(f"no permission to read quotas ({type(e).__name__}); using the configured list: {list(candidates)}")
        return list(candidates)
    out = [it for it in candidates if training_quota(it) >= nodes]
    print(f"quota OK for {nodes} node(s):", out or "none")
    return out


def _reached_training(job_name: str) -> bool:
    d = S.session().client("sagemaker").describe_training_job(TrainingJobName=job_name)
    return any(t["Status"] == "Training" for t in d.get("SecondaryStatusTransitions", []))


def train_with_capacity_retry(make_trainer, data, nodes: int, instance_types=None, rounds: int = 4,
                              pause_s: int = 60):
    """Try each eligible instance type; if the job never leaves 'Pending' (MaxPendingTime), try the next one.

    Returns (trainer, instance_type). A job that STARTED training and failed later (e.g. an injected fault)
    is not retried: that is the behavior we want to measure.
    """
    types = instance_types or eligible(nodes)
    if not types:
        raise RuntimeError("no instance type has enough quota for this number of nodes")
    for r in range(rounds):
        for it in types:
            t = make_trainer(it)
            try:
                t.train(input_data_config=data, wait=True, logs=True)   # shows job progress in the notebook
            except Exception as e:  # job failure: decide whether it was capacity or training
                if "ResourceLimitExceeded" in str(e):
                    print(f"{it}: no quota for {nodes} instance(s) ({type(e).__name__}); trying next")
                    continue
                if t.latest_training_job is None:   # the job was never created: a configuration error, not capacity
                    raise
                name = t.latest_training_job.training_job_name
                if _reached_training(name):
                    print(f"{name}: failed during training ({type(e).__name__})")
                    return t, it
                print(f"{name}: no capacity for {nodes} x {it} (round {r + 1}/{rounds})")
                continue
            return t, it
        time.sleep(pause_s)
    raise RuntimeError("no GPU capacity for the eligible instance types; try again later or use Flexible Training Plans")


def finished_job(run_name: str) -> str | None:
    """Training job of a run already finished in MLflow (to reuse it instead of paying again)."""
    import mlflow

    mlflow.set_tracking_uri(S.mlflow_app_arn())
    r = mlflow.search_runs(experiment_names=[S.MLFLOW_EXPERIMENT], output_format="list",
                           filter_string=f"tags.mlflow.runName = '{run_name}' and attributes.status = 'FINISHED'")
    for run in r:
        jobs = sorted((k for k in run.data.tags if k.startswith("sagemaker_job.")), key=lambda k: int(k.split(".")[1]))
        sm = S.session().client("sagemaker")
        for k in reversed(jobs):  # the most recent job that completed successfully
            name = run.data.tags[k]
            if sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"] == "Completed":
                return name
    return None


def run_or_reuse(run_name: str, make_trainer, data, nodes: int, instance_types=None, reuse: bool = True):
    """Reuse the job if the run already finished; otherwise train with instance/capacity selection.
    Returns (job_name, instance_type)."""
    if reuse and (job := finished_job(run_name)):
        it = S.session().client("sagemaker").describe_training_job(TrainingJobName=job)["ResourceConfig"]["InstanceType"]
        print(f"reusing finished run '{run_name}' → {job} ({it})")
        return job, it
    t, it = train_with_capacity_retry(make_trainer, data, nodes, instance_types)
    return t.latest_training_job.training_job_name, it


def run_jobs(run_name: str) -> list[str]:
    """Training jobs (in order) that wrote to the MLflow run: attempt 1, resume, ..."""
    import mlflow

    mlflow.set_tracking_uri(S.mlflow_app_arn())
    r = mlflow.search_runs(experiment_names=[S.MLFLOW_EXPERIMENT], output_format="list",
                           filter_string=f"tags.mlflow.runName = '{run_name}'")
    if not r:
        return []
    tags = r[0].data.tags
    return [tags[k] for k in sorted((k for k in tags if k.startswith("sagemaker_job.")), key=lambda k: int(k.split(".")[1]))]


def nodes_and_types(preferred_nodes: int = 2, candidates=CANDIDATES):
    """Largest number of nodes (<= preferred) with at least one eligible instance type. E.g. only g5.12xlarge with quota 1 → 1 node.
    Without permission to read quotas, uses PRAGMA_MULTI_NODES (default 1)."""
    import os
    try:
        _training_quotas()
    except Exception as e:
        n = int(os.environ.get("PRAGMA_MULTI_NODES", str(S.MULTI_NODES)))
        print(f"no permission to read quotas ({type(e).__name__}): using {n} node(s) and the list {list(candidates)}")
        return n, list(candidates)
    for n in range(preferred_nodes, 0, -1):
        types = eligible(n, candidates)
        if types:
            if n < preferred_nodes:
                print(f"no quota for {preferred_nodes} nodes: continuing with {n} node(s)")
            return n, types
    raise RuntimeError("no instance type in PRAGMA_INSTANCE_CANDIDATES has training job quota")
