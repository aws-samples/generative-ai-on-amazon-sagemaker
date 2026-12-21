"""Central configuration for the notebooks (single source of truth).

Account, bucket, and role are derived from the active credentials: nothing account-specific is hardcoded.
Any value can be overridden with a PRAGMA_<NAME> environment variable, e.g.:
  PRAGMA_REGION=us-east-1  PRAGMA_PRESET=medium  PRAGMA_STUDIO_DOMAIN_ID=d-xxxxxxxx
Instances: check your account's "for training job usage" quotas (Service Quotas → SageMaker).
"""
from __future__ import annotations

import os
from functools import lru_cache

import boto3


import json as _json
from pathlib import Path as _Path

CONFIG_FILE = _Path(__file__).resolve().parents[1] / "pragma_config.json"  # written by notebook 00 (00_setup_and_data.ipynb)
for _k, _v in (_json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}).items():
    os.environ.setdefault(f"PRAGMA_{_k}", str(_v))  # a variable set in the notebook takes precedence


def save_config(**values) -> None:
    """Persist values (e.g. MLFLOW_ARN, BUCKET, ROLE_ARN) for the following notebooks."""
    cur = _json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    cur.update({k: v for k, v in values.items() if v})
    CONFIG_FILE.write_text(_json.dumps(cur, indent=2))
    print(f"configuration saved to {CONFIG_FILE.name}: {sorted(cur)}")


def _env(name: str, default):
    v = os.environ.get(f"PRAGMA_{name}")
    if v is None:
        return default
    return type(default)(v) if not isinstance(default, str) else v


REGION = _env("REGION", os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2")
os.environ.setdefault("AWS_DEFAULT_REGION", REGION)  # used by the SDK (@remote / ModelTrainer)
PROJECT = _env("PROJECT", "pragma")

# AWS Deep Learning Containers images (PyTorch 2.8, Python 3.12).
# The notebook kernel must be Python 3.12 because of @remote (function serialization).
DLC_ACCOUNT = "763104351884"
GPU_IMAGE = _env("GPU_IMAGE", f"{DLC_ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker")
CPU_IMAGE = _env("CPU_IMAGE", f"{DLC_ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/pytorch-training:2.8.0-cpu-py312-ubuntu22.04-sagemaker")

INSTANCE_DATAPREP = _env("INSTANCE_DATAPREP", "ml.m5.4xlarge")
INSTANCE_REMOTE = _env("INSTANCE_REMOTE", "ml.g5.2xlarge")
WARM_POOL_S = _env("WARM_POOL_S", 900)  # @remote keep-alive; 0 disables it (if the instance warm pool quota is 0)
INSTANCE_MULTI = _env("INSTANCE_MULTI", "ml.g6.12xlarge")
# Default: 1x ml.g5.2xlarge (1 A10G GPU), which usually has capacity. With enough capacity/quota,
# PRAGMA_INSTANCE_CANDIDATES=ml.g5.12xlarge shows DDP across 4 GPUs.
# To scale out: e.g. PRAGMA_INSTANCE_CANDIDATES=ml.p4d.24xlarge,ml.p5.48xlarge and PRAGMA_MULTI_NODES=2
MULTI_NODES = _env("MULTI_NODES", 1)
INSTANCE_CANDIDATES = [x.strip() for x in _env("INSTANCE_CANDIDATES", "ml.g5.2xlarge").split(",") if x.strip()]
MAX_PENDING_S = max(1800, _env("MAX_PENDING_S", 1800))  # max wait for capacity before the next instance type (the API requires >= 1800 s)


def fail_test_steps(instance_type: str) -> tuple[int, int]:
    """(fail_at_step, max_steps) for the fault test: short on 1 GPU, longer on large instances."""
    small = any(instance_type.endswith(x) for x in (".xlarge", ".2xlarge", ".4xlarge", ".8xlarge", ".16xlarge"))
    return (300, 600) if small else (1200, 3000)

PRAGMATIQ_VERSION = _env("PRAGMATIQ_VERSION", "1.1.0")
PRESET = _env("PRESET", "small")          # small ~9M | medium ~94M | large ~940M
N_USERS = _env("N_USERS", 50000)           # synthetic users
DATA_VERSION = _env("DATA_VERSION", "v1")

ROLE_NAME = _env("ROLE_NAME", "PragmaSageMakerExecutionRole")
MLFLOW_APP_NAME = _env("MLFLOW_APP_NAME", "pragma")
MLFLOW_EXPERIMENT = _env("MLFLOW_EXPERIMENT", "pragma")
REGISTERED_MODEL = _env("REGISTERED_MODEL", "pragma-encoder")
STUDIO_DOMAIN_ID = _env("STUDIO_DOMAIN_ID", "")  # optional: Studio domain where the MLflow App shows up by default

TAGS = [{"Key": "project", "Value": PROJECT}, {"Key": "purpose", "Value": "foundation-model-demo"}]


@lru_cache
def session() -> boto3.Session:
    return boto3.Session(region_name=REGION)


@lru_cache
def account_id() -> str:
    return session().client("sts").get_caller_identity()["Account"]


def bucket() -> str:
    # The name contains "sagemaker": the AmazonSageMakerFullAccess managed policy already covers the bucket.
    return _env("BUCKET", f"sagemaker-{PROJECT}-{account_id()}-{REGION}")


def s3(path: str = "") -> str:
    return f"s3://{bucket()}/{path.lstrip('/')}"


def role_arn() -> str:
    """Job role: PRAGMA_ROLE_ARN > project role (if it exists) > Studio execution role."""
    if os.environ.get("PRAGMA_ROLE_ARN"):
        return os.environ["PRAGMA_ROLE_ARN"]
    project = f"arn:aws:iam::{account_id()}:role/{ROLE_NAME}"
    try:
        session().client("iam").get_role(RoleName=ROLE_NAME)
        return project
    except Exception:
        pass
    try:  # inside SageMaker Studio (e.g. accounts without permission to create IAM roles)
        from sagemaker.core.helper.session_helper import get_execution_role
        return get_execution_role()
    except Exception:
        return project


def data_uri() -> str:
    """Tokenized shards (pretraining input)."""
    return s3(f"data/{DATA_VERSION}/tokenized/")


def raw_data_uri() -> str:
    """Raw synthetic dataset (events/profiles/transfers/labels)."""
    return s3(f"data/{DATA_VERSION}/synth/")


def pytorch_data_uri() -> str:
    """Tensors for the native PyTorch track (notebook 04, 04_pytorch_native.ipynb)."""
    return s3(f"data/{DATA_VERSION}/pytorch/")


def mlflow_app_arn() -> str:
    """ARN of the MLflow instance used as the tracking URI.
    PRAGMA_MLFLOW_ARN accepts an existing MLflow App (…:mlflow-app/…) OR tracking server (…:mlflow-tracking-server/…),
    e.g. one created in the console. Without the variable, looks up the project app (created in notebook 00)."""
    if os.environ.get("PRAGMA_MLFLOW_ARN"):
        return os.environ["PRAGMA_MLFLOW_ARN"]
    sm = session().client("sagemaker")
    for app in sm.list_mlflow_apps().get("Summaries", []):
        if app.get("Name") == MLFLOW_APP_NAME:
            return app["Arn"]
    raise RuntimeError(f"MLflow App '{MLFLOW_APP_NAME}' not found: run notebook 00 (00_setup_and_data.ipynb) first.")


def summary() -> dict:
    return {"region": REGION, "account": account_id(), "bucket": bucket(), "role": role_arn(),
            "gpu_image": GPU_IMAGE, "instance_remote": INSTANCE_REMOTE,
            "multi_node": f"{MULTI_NODES} node(s), instance type chosen by quota (pragma_sm/capacity.py)", "preset": PRESET, "n_users": N_USERS}
