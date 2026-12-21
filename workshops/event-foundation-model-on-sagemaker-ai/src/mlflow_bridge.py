"""Mirrors pragmatiq's metrics.jsonl to the SageMaker MLflow App, without changing the model code.

- runs only on global rank 0;
- is idempotent across restarts: stores run_id and the last logged step inside the run
  directory (which lives in /opt/ml/checkpoints and is synced with S3). A relaunched job
  continues the SAME MLflow run, and the curve shows the recovery "gap".
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path

_SAFE = re.compile(r"[^0-9A-Za-z_\-./ ]")
_PERF = ("tokens_per_sec", "tokens_per_sec_window", "samples_per_sec", "events_per_sec", "step_time")


def metric_name(key: str) -> str:
    """MLflow metric namespaces: train/ (model), perf/ (throughput), system/ (hardware)."""
    k = _SAFE.sub("_", key)
    if k.startswith(("train/", "perf/", "system/")):
        return k
    if "gpu" in k or "mem" in k:
        return f"system/{k}"   # System metrics tab in the MLflow UI
    if k in _PERF:
        return f"perf/{k}"
    return f"train/{k}"


def is_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


class MlflowBridge:
    def __init__(self, run_dir: Path, run_name: str, experiment: str, tags: dict, params: dict,
                 interval_s: float = 15.0):
        self.run_dir = Path(run_dir)
        self.run_name, self.experiment, self.tags, self.params = run_name, experiment, tags, params
        self.interval_s = interval_s
        self.enabled = is_rank0() and bool(os.environ.get("MLFLOW_TRACKING_URI"))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self.run_id = None
        self._state = self.run_dir / ".mlflow_state.json"

    # ------------------------------------------------------------------
    def start(self) -> "MlflowBridge":
        if not self.enabled:
            return self
        import mlflow

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        try:
            import psutil  # noqa: F401  (system metrics: GPU/CPU/memory in the System metrics tab)
            sysm = True
        except ImportError:
            sysm = False
            print("[mlflow] psutil not installed: continuing without system metrics", flush=True)
        mlflow.set_experiment(self.experiment)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        st = self._load_state()
        if st.get("run_id"):
            self.run_id = st["run_id"]
            mlflow.start_run(run_id=self.run_id, log_system_metrics=sysm)
            mlflow.set_tag("resumed_count", str(int(st.get("resumed_count", 0)) + 1))
            st["resumed_count"] = int(st.get("resumed_count", 0)) + 1
            print(f"[mlflow] continuing run {self.run_id}", flush=True)
        else:
            run = mlflow.start_run(run_name=self.run_name, tags=self.tags, log_system_metrics=sysm)
            self.run_id = run.info.run_id
            mlflow.log_params(self.params)
            st = {"run_id": self.run_id, "last_step": -1, "resumed_count": 0}
            print(f"[mlflow] new run {self.run_id}", flush=True)
        job = os.environ.get("TRAINING_JOB_NAME")
        if job:
            mlflow.set_tag(f"sagemaker_job.{st.get('resumed_count', 0)}", job)
        self._save_state(st)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self, status: str = "FINISHED") -> None:
        if not self.enabled:
            return
        import mlflow

        self._stop.set()
        if self._thread:
            self._thread.join(timeout=60)
        self._flush()
        if status != "FINISHED":
            mlflow.set_tag("last_exit", status)
        mlflow.end_run(status=status)

    def flush_now(self) -> None:
        if self.enabled:
            self._flush()

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._flush()
            except Exception as e:  # tracking never breaks training
                print(f"[mlflow] warning: {e}", flush=True)

    def _flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        import mlflow

        f = self.run_dir / "metrics.jsonl"
        if not f.exists():
            return
        st = self._load_state()
        last = int(st.get("last_step", -1))
        batch, max_step = [], last
        with open(f) as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                step = int(row.get("step", -1))
                if step <= last:
                    continue
                ts = int(time.time() * 1000)
                for k, v in row.items():
                    if k == "step" or not isinstance(v, (int, float)) or isinstance(v, bool):
                        continue
                    if math.isnan(v) or math.isinf(v):
                        continue
                    batch.append(mlflow.entities.Metric(metric_name(k), float(v), ts, step))
                max_step = max(max_step, step)
        for i in range(0, len(batch), 900):
            mlflow.MlflowClient().log_batch(self.run_id, metrics=batch[i:i + 900])
        if max_step > last:
            st["last_step"] = max_step
            self._save_state(st)

    def _load_state(self) -> dict:
        try:
            return json.loads(self._state.read_text())
        except Exception:
            return {}

    def _save_state(self, st: dict) -> None:
        self._state.write_text(json.dumps(st))
