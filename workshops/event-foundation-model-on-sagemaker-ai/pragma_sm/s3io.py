"""Upload/download of directories to/from S3 (used in the notebooks and inside @remote jobs)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config

_CFG = Config(max_pool_connections=32)


def _split(uri: str):
    b, _, k = uri.replace("s3://", "", 1).partition("/")
    return b, k.rstrip("/")


def upload_dir(local: str, uri: str) -> int:
    bucket, prefix = _split(uri)
    s3 = boto3.client("s3", config=_CFG)
    files = [p for p in Path(local).rglob("*") if p.is_file()]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda p: s3.upload_file(str(p), bucket, f"{prefix}/{p.relative_to(local).as_posix()}"), files))
    return len(files)


def download_dir(uri: str, local: str) -> int:
    bucket, prefix = _split(uri)
    s3 = boto3.client("s3", config=_CFG)
    keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/")
            for o in page.get("Contents", [])]
    def get(k):
        dst = Path(local) / k[len(prefix) + 1:]
        dst.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(dst))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, keys))
    return len(keys)


def exists(uri: str) -> bool:
    bucket, prefix = _split(uri)
    r = boto3.client("s3", config=_CFG).list_objects_v2(Bucket=bucket, Prefix=prefix + "/", MaxKeys=1)
    return r.get("KeyCount", 0) > 0
