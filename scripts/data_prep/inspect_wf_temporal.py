"""Inspect the Proteus / WFlib TemporalDrift dataset (single-tab Tor WF).

Files: train, valid, day14, day30, day90, day150, day270 (X = direction*timestamp
cell sequences, y = site labels). Reports per-split shapes, #classes, class
balance, sequence-length stats, and confirms label-set consistency across the
time axis so we can build the degradation-over-time / maintenance figure.
"""
from pathlib import Path
import numpy as np

DATA_DIR = Path("/home/anatbr/students/noamshakedc/datasets/wf_temporal_dl/TemporalDrift")
SPLITS = ["train", "valid", "day14", "day30", "day90", "day150", "day270"]

summary = {}
train_classes = None
for s in SPLITS:
    p = DATA_DIR / f"{s}.npz"
    if not p.exists():
        print(f"missing {p}")
        continue
    d = np.load(p)
    X, y = d["X"], d["y"]
    y = y.ravel()
    vals, counts = np.unique(y, return_counts=True)
    nz = (X[: min(len(X), 4000)] != 0).sum(axis=-1)
    absmax = np.abs(X[: min(len(X), 4000)]).max()
    print(f"\n=== {s} ===")
    print(f"  X: {X.shape} {X.dtype}   y: {y.shape} {y.dtype}")
    print(f"  #instances={len(y)}  #classes={len(vals)}  "
          f"class-count min/med/max={counts.min()}/{int(np.median(counts))}/{counts.max()}")
    print(f"  seq nonzero len min/med/max={nz.min()}/{int(np.median(nz))}/{nz.max()}  |val|max={absmax:.2f}")
    print(f"  label range [{vals.min()},{vals.max()}]  first20 y: {y[:20]}")
    if s == "train":
        train_classes = set(vals.tolist())
    else:
        cur = set(vals.tolist())
        missing = train_classes - cur if train_classes else set()
        extra = cur - train_classes if train_classes else set()
        print(f"  vs train: missing {len(missing)} classes, extra {len(extra)} classes")
    summary[s] = (len(y), len(vals))
    d.close()

print("\n--- summary (instances, classes) ---")
for s in SPLITS:
    if s in summary:
        print(f"  {s:8s}: {summary[s]}")
