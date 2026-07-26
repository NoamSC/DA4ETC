"""Precompute Multimodal_WF inputs for the TemporalDrift splits.

Raw npz: X = [N, 10000] float, value = direction * timestamp(sec); y = site label.
For each split we emit a cache npz with:
  ppi       [N, 2, seq_len] float16   channel0 = direction sign, channel1 = inter-arrival-time (z-normed)
  flowstats [N, 8]          float32   aggregates (z-normed): n_cells, n_up, n_down,
                                       up/down, duration, iat_mean, iat_std, flips
  y         [N]             int64

Normalization stats (iat channel + flowstats mean/std) are computed on the TRAIN
split only and reused for every split (shared-normalization protocol, matching the
CESNET benchmark). Stats saved to <cache>/wf_norm_stats.npz.

Run per split (SLURM array or loop). CPU-only.
"""
import argparse
from pathlib import Path

import numpy as np

RAW = Path("/home/anatbr/dataset/wf_temporal/TemporalDrift")
CACHE = Path("/home/anatbr/dataset/wf_temporal/cache")
SPLITS = ["train", "valid", "day14", "day30", "day90", "day150", "day270"]


def compute(X, seq_len):
    """X: [N, Lraw] float. Returns ppi [N,2,seq_len] float32 (raw, pre-norm) and
    flowstats [N,8] float32 (raw)."""
    N = X.shape[0]
    sign = np.sign(X).astype(np.float32)
    absX = np.abs(X).astype(np.float32)
    # inter-arrival time along the sequence; negative jump at padding boundary -> clip
    iat = np.diff(absX, axis=1, prepend=0.0)
    iat[iat < 0] = 0.0
    # align to seq_len
    def align(A):
        if A.shape[1] >= seq_len:
            return A[:, :seq_len]
        return np.pad(A, ((0, 0), (0, seq_len - A.shape[1])), constant_values=0)
    ppi = np.stack([align(sign), align(iat)], axis=1).astype(np.float32)  # [N,2,seq_len]

    # flowstats from the FULL raw trace (not truncated)
    nz = X != 0
    n_cells = nz.sum(1).astype(np.float32)
    n_up = (sign > 0).sum(1).astype(np.float32)
    n_down = (sign < 0).sum(1).astype(np.float32)
    updown = n_up / np.maximum(n_down, 1.0)
    duration = absX.max(1)
    iat_full = np.diff(absX, axis=1, prepend=0.0)
    iat_full[iat_full < 0] = 0.0
    denom = np.maximum(n_cells - 1, 1.0)
    iat_mean = iat_full.sum(1) / denom
    iat_sq = (iat_full ** 2).sum(1) / denom
    iat_std = np.sqrt(np.maximum(iat_sq - iat_mean ** 2, 0.0))
    flips = (np.abs(np.diff(sign, axis=1)) > 0).sum(1).astype(np.float32)
    flow = np.stack([n_cells, n_up, n_down, updown, duration, iat_mean, iat_std, flips], axis=1)
    return ppi, flow.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=SPLITS + ["all"])
    ap.add_argument("--seq_len", type=int, default=5000)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    # ensure train norm stats exist (needed by every split)
    stats_path = CACHE / "wf_norm_stats.npz"
    if not stats_path.exists():
        print("computing train normalization stats...")
        d = np.load(RAW / "train.npz")
        Xtr = d["X"]; d.close()
        ppi_tr, flow_tr = compute(Xtr, args.seq_len)
        # iat channel stats over nonzero entries only (channel 1)
        iat_vals = ppi_tr[:, 1, :]
        mask = iat_vals > 0
        iat_mean = float(iat_vals[mask].mean()) if mask.any() else 0.0
        iat_std = float(iat_vals[mask].std()) if mask.any() else 1.0
        flow_mean = flow_tr.mean(0)
        flow_std = flow_tr.std(0) + 1e-6
        np.savez(stats_path, iat_mean=iat_mean, iat_std=iat_std,
                 flow_mean=flow_mean, flow_std=flow_std, seq_len=args.seq_len)
        print(f"  iat_mean={iat_mean:.4f} iat_std={iat_std:.4f}")
        print(f"  flow_mean={flow_mean}")
        print(f"  flow_std={flow_std}")
    st = np.load(stats_path)
    iat_mean, iat_std = float(st["iat_mean"]), float(st["iat_std"])
    flow_mean, flow_std = st["flow_mean"], st["flow_std"]

    todo = SPLITS if args.split == "all" else [args.split]
    for s in todo:
        out = CACHE / f"{s}.npz"
        if out.exists():
            print(f"{out} exists, skipping")
            continue
        d = np.load(RAW / f"{s}.npz")
        X, y = d["X"], d["y"].astype(np.int64).ravel(); d.close()
        ppi, flow = compute(X, args.seq_len)
        # normalize iat channel (channel 1); leave direction channel as sign
        ppi[:, 1, :] = (ppi[:, 1, :] - iat_mean) / iat_std
        flow = (flow - flow_mean) / flow_std
        np.savez(out, ppi=ppi.astype(np.float16), flowstats=flow.astype(np.float32), y=y)
        print(f"saved {out}: ppi{ppi.shape} flow{flow.shape} y{y.shape}")


if __name__ == "__main__":
    main()
