"""Event encoder in PLAIN PyTorch (no pragmatiq / Lightning): an "under the hood" view of what Pragma does.

- data: tokens.npy [users, events, slots] from prep_pt.py (slot = source, gap, key=value fields)
- model: per-slot embedding (summed) + position → nn.TransformerEncoder → head that reconstructs the tokens
- objective: masked event modeling (masks 15% of events and predicts all tokens of each masked event)
- distributed: torch.distributed + DistributedDataParallel, launched by torchrun (ModelTrainer/HyperPod)
  or as a single process (@remote)
- checkpoint: last.pt in <runs_root>/<run>/checkpoints (/opt/ml/checkpoints = synced with S3) + resume
- tracking: metrics.jsonl → MLflow App (same bridge and train/ perf/ system/ namespaces as pragmatiq)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlflow_bridge import MlflowBridge, is_rank0  # noqa: E402


# ----------------------------------------------------------------------------- data
class EventSequences(Dataset):
    def __init__(self, data_dir: str):
        self.meta = json.loads((Path(data_dir) / "meta.json").read_text())
        self.x = np.load(Path(data_dir) / "tokens.npy", mmap_mode="r")

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(self.x[i], dtype=np.int64))


def mask_events(x: torch.Tensor, p: float, mask_id: int, gen: torch.Generator):
    """Mask whole events (all slots). Returns masked input, target (-100 = ignore), and the event mask."""
    real = x[..., 0] != 0                                        # event exists (not padding)
    m = (torch.rand(real.shape, generator=gen, device=x.device) < p) & real
    target = torch.where(m[..., None] & (x != 0), x, torch.full_like(x, -100))
    inp = x.clone()
    inp[m] = mask_id
    return inp, target, m


# ----------------------------------------------------------------------------- model
class EventEncoder(nn.Module):
    def __init__(self, vocab: int, seq_len: int, n_slots: int, d: int = 256, layers: int = 4, heads: int = 4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.slot = nn.Parameter(torch.zeros(n_slots, d))       # identity of each event slot
        self.pos = nn.Embedding(seq_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_slots * d)                   # one vector per slot → logits via tied embedding
        self.n_slots, self.d = n_slots, d

    def embed_events(self, x):                                   # x: [B, L, S]
        e = (self.tok(x) + self.slot).sum(dim=2)                 # sum of slots → event embedding
        return e + self.pos(torch.arange(x.shape[1], device=x.device))

    def encode(self, x):
        """Contextual embedding of each event [B, L, d]: this is what is delivered downstream as the 'embedding'."""
        pad = x[..., 0] == 0
        return self.norm(self.encoder(self.embed_events(x), src_key_padding_mask=pad))

    def forward(self, x, masked):
        """Token logits for the masked events [N, S, V] (weights tied to the input embedding)."""
        h = self.encode(x)[masked]                               # [N, d]
        z = self.head(h).view(-1, self.n_slots, self.d)
        return z @ self.tok.weight.T


# ----------------------------------------------------------------------------- utilities
def setup_dist():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    dev = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return rank, world, dev


def save_ckpt(path: Path, model, opt, sched, step):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, tmp)
    tmp.replace(path)                                            # atomic write


def fault_injector(run_dir: Path, fail_at: int, stop: threading.Event):
    """Same injected fault as launch.py: kills rank 0 after a checkpoint with step >= N."""
    marker, ckpt, metrics = run_dir / "FAULT_INJECTED", run_dir / "checkpoints" / "last.pt", run_dir / "metrics.jsonl"
    if fail_at < 0 or marker.exists():
        return
    while not stop.wait(5):
        if ckpt.exists() and metrics.exists():
            try:
                step = int(json.loads(metrics.read_text().strip().splitlines()[-1])["step"])
            except Exception:
                continue
            if step >= fail_at:
                marker.write_text(json.dumps({"step": step}))
                print(f"[fault] *** fault injected at step {step} ***", flush=True)
                time.sleep(float(os.environ.get("PRAGMA_FAULT_SYNC_WAIT", "60")))
                os._exit(17)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    a = lambda n, **k: p.add_argument(f"--{n}", f"--{n.replace('-', '_')}", dest=n.replace("-", "_"), **k)
    a("run-name", default="pt-encoder"); a("max-steps", type=int, default=600); a("batch-size", type=int, default=64)
    a("lr", type=float, default=3e-4); a("d-model", type=int, default=256); a("layers", type=int, default=4)
    a("mask-prob", type=float, default=0.15); a("checkpoint-every-min", type=float, default=2.0)
    a("fail-at-step", type=int, default=-1); a("log-every", type=int, default=20); a("seed", type=int, default=0)
    a("platform", default="training-jobs"); a("experiment", default=os.environ.get("MLFLOW_EXPERIMENT", "pragma"))
    a("data", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    a("runs-root", default="/opt/ml/checkpoints" if os.path.isdir("/opt/ml/checkpoints") else "/opt/ml/output/runs")
    a("model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, unknown = p.parse_known_args(argv)
    return args


# ----------------------------------------------------------------------------- training
def main(argv=None):
    args = parse_args(argv)
    rank, world, dev = setup_dist()
    torch.manual_seed(args.seed + rank)
    ds = EventSequences(args.data)
    meta = ds.meta
    run_dir = Path(args.runs_root) / args.run_name
    ckpt_path = run_dir / "checkpoints" / "last.pt"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    model = EventEncoder(meta["vocab"], meta["seq_len"], meta["n_slots"], d=args.d_model, layers=args.layers).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    ddp = DDP(model, device_ids=[dev.index] if dev.type == "cuda" else None) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(100, args.max_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.max_steps) / args.max_steps)))

    step = 0
    if ckpt_path.exists():                                       # resume (all ranks read the same file)
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = int(ck["step"])
    if rank == 0:
        print(f"[train_pt] PyTorch {torch.__version__} | world={world} | params={n_params/1e6:.1f}M | "
              f"users={meta['users']} | resume_step={step}", flush=True)

    bridge = MlflowBridge(run_dir, run_name=args.run_name, experiment=args.experiment,
                          tags={"platform": args.platform, "framework": "pytorch-native", "nodes": os.environ.get("SM_HOST_COUNT", "1"),
                                "instance_type": os.environ.get("SM_CURRENT_INSTANCE_TYPE", "unknown")},
                          params={"framework": "pytorch-native", "world_size": world, "params_M": round(n_params / 1e6, 2),
                                  "d_model": args.d_model, "layers": args.layers, "batch_size": args.batch_size,
                                  "lr": args.lr, "max_steps": args.max_steps}).start()
    stop = threading.Event()
    if rank == 0:
        threading.Thread(target=fault_injector, args=(run_dir, args.fail_at_step, stop), daemon=True).start()

    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None, drop_last=True,
                        num_workers=2, pin_memory=dev.type == "cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + rank + step)
    amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    metrics_f = open(run_dir / "metrics.jsonl", "a") if rank == 0 else None
    last_ckpt, t_log, ev_log, epoch = time.time(), time.time(), 0, step // max(1, len(loader))
    model.train()
    try:
        while step < args.max_steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for x in loader:
                if step >= args.max_steps:
                    break
                x = x.to(dev, non_blocking=True)
                inp, target, m = mask_events(x, args.mask_prob, meta["mask"], gen)
                with amp:
                    logits = ddp(inp, m)                          # only masked events go through the head
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target[m].reshape(-1),
                                           ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                ev_log += int((x[..., 0] != 0).sum()) * world

                if step % args.log_every == 0 or step == 1:
                    with torch.no_grad():
                        t = target[m]
                        acc = ((logits.argmax(-1) == t) & (t != -100)).sum() / (t != -100).sum().clamp(min=1)
                    stats = torch.tensor([loss.item(), acc.item()], device=dev)
                    if world > 1:
                        dist.all_reduce(stats); stats /= world
                    dt = time.time() - t_log
                    if rank == 0:
                        row = {"step": step, "loss": stats[0].item(), "mlm_acc": stats[1].item(), "grad_norm": float(gn),
                               "lr": sched.get_last_lr()[0], "events_per_sec": ev_log / max(dt, 1e-6),
                               "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}
                        metrics_f.write(json.dumps(row) + "\n"); metrics_f.flush()
                        print(f"step {step}/{args.max_steps}  loss {row['loss']:.4f}  acc {row['mlm_acc']:.3f}  "
                              f"{row['events_per_sec']:,.0f} events/s", flush=True)
                    t_log, ev_log = time.time(), 0

                if (time.time() - last_ckpt) / 60 >= args.checkpoint_every_min:
                    if rank == 0:
                        save_ckpt(ckpt_path, model, opt, sched, step)
                    if world > 1:
                        dist.barrier()
                    last_ckpt = time.time()
            epoch += 1
        if rank == 0:
            save_ckpt(ckpt_path, model, opt, sched, step)
    except BaseException:
        stop.set(); bridge.stop("FAILED"); raise
    stop.set()

    status = "FINISHED"
    try:
        if rank == 0:
            Path(args.model_dir).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), Path(args.model_dir) / "encoder.pt")
            (Path(args.model_dir) / "meta.json").write_text(json.dumps(meta | {"d_model": args.d_model, "layers": args.layers}))
            if bridge.enabled:
                import mlflow
                bridge.flush_now()
                try:   # native PyTorch model in MLflow (pickle: compatible with MLflow 3.16 and newer)
                    mlflow.pytorch.log_model(model.cpu(), name="model", serialization_format="pickle")
                except TypeError:
                    mlflow.pytorch.log_model(model.cpu(), name="model")
    except BaseException:
        status = "FAILED"; raise
    finally:
        bridge.stop(status)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
