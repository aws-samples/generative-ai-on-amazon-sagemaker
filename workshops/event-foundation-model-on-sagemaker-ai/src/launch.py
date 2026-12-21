"""pragmatiq pretraining entrypoint on SageMaker (Training Jobs and HyperPod).

Run ONCE per process by torchrun (ModelTrainer + Torchrun) or by hyperpodrun
(HyperPod training operator). Lightning Fabric reads RANK/WORLD_SIZE/LOCAL_RANK from the environment.

Layout:
  data         : $SM_CHANNEL_TRAIN (tokenized shards)            | --data
  runs_root    : /opt/ml/checkpoints (synced with S3)            | --runs-root
  final model  : /opt/ml/model (becomes model.tar.gz in S3)

Injected fault (--fail-at-step N): after the first checkpoint with step >= N, rank 0
writes a marker in the run directory and kills the process. The marker is synced to S3 too,
so the job relaunched with the same checkpoint_s3_uri does NOT fail again: it resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlflow_bridge import MlflowBridge, is_rank0  # noqa: E402


def _arg(p, name, **kw):
    p.add_argument(f"--{name}", f"--{name.replace('-', '_')}", dest=name.replace("-", "_"), **kw)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    _arg(p, "run-name", default="pragma")
    _arg(p, "preset", default="small")
    _arg(p, "max-steps", type=int, default=0, help="0 = pragmatiq automatic schedule")
    _arg(p, "checkpoint-every-min", type=float, default=2.0)
    _arg(p, "fail-at-step", type=int, default=-1)
    _arg(p, "platform", default="training-jobs")
    _arg(p, "experiment", default=os.environ.get("MLFLOW_EXPERIMENT", "pragma"))
    _arg(p, "data", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    _arg(p, "runs-root", default="/opt/ml/checkpoints" if os.path.isdir("/opt/ml/checkpoints") else "/opt/ml/output/runs")
    _arg(p, "model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, unknown = p.parse_known_args(argv)
    if unknown:
        print(f"[launch] ignored arguments: {unknown}", flush=True)
    return args


def num_nodes() -> int:
    if os.environ.get("SM_HOST_COUNT"):
        return int(os.environ["SM_HOST_COUNT"])
    if os.environ.get("SM_HOSTS"):
        return len(json.loads(os.environ["SM_HOSTS"]))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    return max(1, world // max(1, local))


def fault_injector(run_dir: Path, fail_at: int, stop: threading.Event) -> None:
    marker = run_dir / "FAULT_INJECTED"
    if fail_at < 0 or marker.exists():
        return
    ckpt = run_dir / "checkpoints" / "last.pt"
    metrics = run_dir / "metrics.jsonl"
    while not stop.wait(5):
        if not (ckpt.exists() and metrics.exists()):
            continue
        try:
            step = int(json.loads(metrics.read_text().strip().splitlines()[-1])["step"])
        except Exception:
            continue
        if step >= fail_at:
            marker.write_text(json.dumps({"step": step, "time": time.time()}))
            print(f"[fault] *** fault injected at step {step}: waiting for checkpoint sync, then killing the process ***", flush=True)
            time.sleep(float(os.environ.get("PRAGMA_FAULT_SYNC_WAIT", "60")))  # gives the SageMaker agent time to upload last.pt + marker to S3
            os._exit(17)


def _copy_if_present(src, dst):
    try:
        return shutil.copy2(src, dst)
    except FileNotFoundError:
        return dst


def export_model(run_dir: Path, out_dir: Path) -> Path:
    """Slim copy of the run (last.pt, tokenizer, configs) to /opt/ml/model."""
    dst = out_dir / "run_dir"
    if dst.exists():
        shutil.rmtree(dst)
    # the SageMaker checkpoint agent creates/deletes *.sagemaker-uploaded files here while we copy: skip them and tolerate vanished files
    shutil.copytree(run_dir, dst, copy_function=_copy_if_present,
                    ignore=shutil.ignore_patterns("tb", "debug", "FAULT_INJECTED", ".mlflow_state.json", "*.sagemaker-uploaded"))
    ck = dst / "checkpoints"
    for f in ck.glob("*.pt"):
        if f.name != "last.pt":
            f.unlink()
    return dst


def main(argv=None):
    args = parse_args(argv)
    from pragmatiq import api
    import pragmatiq

    nodes = num_nodes()
    run_dir = Path(args.runs_root) / args.run_name
    resuming = (run_dir / "checkpoints" / "last.pt").exists()
    rank0 = is_rank0()
    if rank0:
        print(f"[launch] pragmatiq {pragmatiq.__version__} | nodes={nodes} world={os.environ.get('WORLD_SIZE', '1')} "
              f"| data={args.data} | run_dir={run_dir} | resume={resuming}", flush=True)

    bridge = MlflowBridge(
        run_dir, run_name=args.run_name, experiment=args.experiment,
        tags={"platform": args.platform, "preset": args.preset, "nodes": str(nodes),
              "instance_type": os.environ.get("SM_CURRENT_INSTANCE_TYPE", "unknown")},
        params={"preset": args.preset, "nodes": nodes, "world_size": os.environ.get("WORLD_SIZE", "1"),
                "max_steps": args.max_steps, "checkpoint_every_min": args.checkpoint_every_min,
                "pragmatiq_version": pragmatiq.__version__},
    ).start()

    stop = threading.Event()
    if rank0:
        threading.Thread(target=fault_injector, args=(run_dir, args.fail_at_step, stop), daemon=True).start()

    overrides = {"num_nodes": nodes, "checkpoint_every_min": args.checkpoint_every_min}
    if args.max_steps > 0:
        overrides["max_steps"] = args.max_steps
    t0 = time.time()
    try:
        summary = api.pretrain(args.data, args.run_name, model_size=args.preset, config="auto",
                               runs_root=args.runs_root, resume="auto" if resuming else None, **overrides)
    except BaseException:
        stop.set()
        bridge.stop("FAILED")
        raise
    stop.set()

    status = "FINISHED"
    try:
        if rank0:
            print("[launch] summary:", json.dumps(summary, default=str), flush=True)
            model_root = Path(args.model_dir)
            model_root.mkdir(parents=True, exist_ok=True)
            slim = export_model(run_dir, model_root)
            if bridge.enabled:
                import mlflow
                from pragmatiq.inference.serve.pyfunc import mlflow_pyfunc_class

                bridge.flush_now()
                mlflow.log_metric("perf/wall_clock_s_last_attempt", time.time() - t0)
                for k, v in (summary.get("last_metrics") or {}).items():
                    if isinstance(v, (int, float)) and k.startswith(("loss", "mlm_acc")):
                        mlflow.log_metric(f"final/{k}", float(v))
                for name in ("run.yaml", "meta.json", "metrics.jsonl"):
                    if (slim / name).exists():
                        mlflow.log_artifact(str(slim / name), artifact_path="run")
                mlflow.pyfunc.log_model(
                    name="model", python_model=mlflow_pyfunc_class()(),
                    artifacts={"run_dir": str(slim)},
                    pip_requirements=[f"pragmatiq=={pragmatiq.__version__}"],
                )
    except BaseException:
        status = "FAILED"
        raise
    finally:
        bridge.stop(status)


if __name__ == "__main__":
    main()
