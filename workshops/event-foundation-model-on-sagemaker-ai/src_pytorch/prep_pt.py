"""Preprocessing WITHOUT pragmatiq: events.parquet → tensor [users, events, fields] (int32).

Each event becomes a row of tokens:  [source, gap since the previous event, field_1, ..., field_F]
- field = "key=value"; numeric values are discretized into log2 buckets (e.g. amount=+b06)
- tokens via hashing (fixed vocabulary, single pass, no global dictionary)
- per user, keeps the last L events (left-padded with 0)
Output: tokens.npy + meta.json (the format train_pt.py reads).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

PAD, MASK, UNK = 0, 1, 2
N_SPECIAL = 3


def hash_tokens(strings: pd.Series, vocab: int) -> np.ndarray:
    h = pd.util.hash_array(strings.to_numpy(dtype=object), categorize=True)
    return (h % np.uint64(vocab - N_SPECIAL)).astype(np.int64) + N_SPECIAL


def log_bucket(x: np.ndarray) -> np.ndarray:
    b = np.floor(np.log2(np.abs(x) + 1.0)).clip(0, 40).astype(int)
    return np.where(x < 0, -b, b)


def encode_batch(tb, vocab: int, n_fields: int):
    users = tb.column("user_id").to_pandas().str.slice(2).astype(np.int64).to_numpy()
    ts = pc.cast(tb.column("ts"), "int64").to_numpy() // 1_000_000           # seconds
    src_tok = hash_tokens("src=" + tb.column("source").to_pandas(), vocab)

    fields = tb.column("fields")
    if hasattr(fields, "combine_chunks"):   # Table → ChunkedArray; RecordBatch → Array
        fields = fields.combine_chunks()
    off = fields.offsets.to_numpy()                                         # MapArray: offsets per event
    parent = np.repeat(np.arange(len(fields)), np.diff(off))
    keys = fields.keys.slice(off[0], off[-1] - off[0]).to_pandas()
    vals = fields.items.slice(off[0], off[-1] - off[0]).to_pandas().fillna("")
    num = pd.to_numeric(vals, errors="coerce")
    is_num = num.notna().to_numpy()
    vnorm = vals.astype(object)
    vnorm[is_num] = pd.Series(log_bucket(num[is_num].to_numpy())).map(lambda b: f"{b:+03d}b").to_numpy()
    tok = hash_tokens(keys + "=" + vnorm.astype(str), vocab)

    # position of the field within the event
    starts = np.r_[0, np.flatnonzero(np.diff(parent)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(parent)]))
    pos = np.arange(len(parent)) - first
    ev_fields = np.zeros((tb.num_rows, n_fields), dtype=np.int32)
    keep = pos < n_fields
    ev_fields[parent[keep], pos[keep]] = tok[keep]
    return users, ts, src_tok.astype(np.int32), ev_fields


def build(events_path: str, out_dir: str, vocab: int = 16384, seq_len: int = 128, n_fields: int = 8,
          batch_rows: int = 2_000_000) -> dict:
    t0 = time.time()
    pf = pq.ParquetFile(events_path)
    parts = [encode_batch(b, vocab, n_fields) for b in pf.iter_batches(batch_size=batch_rows,
                                                                        columns=["user_id", "ts", "source", "fields"])]
    users = np.concatenate([p[0] for p in parts]); ts = np.concatenate([p[1] for p in parts])
    src = np.concatenate([p[2] for p in parts]); fl = np.concatenate([p[3] for p in parts])
    del parts

    order = np.lexsort((ts, users))
    users, ts, src, fl = users[order], ts[order], src[order], fl[order]
    gap = np.diff(ts, prepend=ts[0]).astype(np.float64)
    new_user = np.r_[True, users[1:] != users[:-1]]
    gap[new_user] = 0
    gap_tok = hash_tokens(pd.Series(log_bucket(gap)).map(lambda b: f"gap={b:+03d}"), vocab).astype(np.int32)

    uniq, start, count = np.unique(users, return_index=True, return_counts=True)
    U = len(uniq)
    out = np.zeros((U, seq_len, 2 + n_fields), dtype=np.int32)
    ev = np.concatenate([src[:, None], gap_tok[:, None], fl], axis=1)
    for i in range(U):  # last seq_len events of each user (left padding)
        s, c = start[i], count[i]
        take = min(c, seq_len)
        out[i, seq_len - take:] = ev[s + c - take: s + c]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(out_dir) / "tokens.npy", out)
    meta = {"vocab": vocab, "seq_len": seq_len, "n_slots": 2 + n_fields, "users": int(U),
            "events": int(len(users)), "pad": PAD, "mask": MASK, "unk": UNK, "seconds": round(time.time() - t0, 1)}
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    a = ap.parse_args()
    print(build(a.events, a.out, seq_len=a.seq_len))
