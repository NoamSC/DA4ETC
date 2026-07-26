"""
Compute CLIP+MASK normalization statistics for the CESNET multimodal backbone,
matching the upstream cesnet-datazoo / cesnet-models preprocessing recipe.

This is the "normfix" recipe that repairs the MEDIUM-severity divergence flagged in
results/critics/backbone_arch_audit.md (§2.5): the legacy stats are a plain per-cell
global z-score with NO clipping and NO padding mask, so pad-zeros contaminate the
per-cell PPI mean/std and heavy-tailed IPT/SIZE features go un-clipped.

Upstream recipe (verbatim from cesnet-models transforms.py + cesnet-datazoo
data_scalers.py, defaults confirmed 2026-07-16):

  PPI  (channels IPT=0, DIR=1, SIZE=2, 30 packet positions):
    - IPT  : np.clip to [0, 65000], then StandardScaler fit on a SINGLE flattened
             column over all NON-PADDED positions and all flows (ONE scalar mean/std).
    - SIZE : np.clip to [1, 1500], then StandardScaler (same ONE-scalar fit).
    - DIR  : left RAW (no clip, no scale). Used only to build the padding mask.
    - padding position := DIR == 0 (no packet). Masked out (NaN) before fitting the
      scaler; restored to 0 after transform at load time.

  Flowstats (44 features):
    - per-feature clip to [0, per-feature 0.99 quantile] (quantile over train samples),
    - then RobustScaler: (x - median) / IQR, where IQR = P75 - P25, fit per feature
      on the clipped data.

Storage layout (consumed by data_utils/cesnet_dataloader.py clip_mask branch):
  ppi_mean, ppi_std          : (3, 30) float32  -- per-channel scalar broadcast over
                               the 30 positions. DIR row = 0 mean / 1 std (identity, so
                               the raw DIR channel passes through unchanged).
  flowstats_mean, flowstats_std : (44,) float32 -- median / IQR (RobustScaler params).
  ppi_clip_lo, ppi_clip_hi   : (3,) float32     -- per-channel clip bounds; DIR = +-inf.
  flowstats_clip_lo, flowstats_clip_hi : (44,) float32 -- lo=0, hi=per-feature 0.99 quantile.

The dataloader auto-detects this file by the presence of the *_clip_* keys and applies
the clip+mask path; legacy files (no clip keys) keep the exact old behavior.

Run from repo root with the ml2 python. GPU not required (CPU-only numpy/pyarrow).
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import json
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data_utils.cesnet_dataloader import create_parquet_loader

# ---- upstream constants (confirmed from cesnet-models, 2026-07-16) ----
PPI_IPT_POS, PPI_DIR_POS, PPI_SIZE_POS = 0, 1, 2
IPT_MIN, IPT_MAX = 0.0, 65000.0        # ClipAndScalePPI defaults
PSIZES_MIN, PSIZES_MAX = 1.0, 1500.0   # ClipAndScalePPI defaults
FLOWSTATS_QUANTILE_CLIP = 0.99         # ClipAndScaleFlowstats default
MAX_PACKETS = 30
N_FLOWSTATS = 44

PPI_CHANNEL_NAMES = np.array(['PPI_IPT', 'PPI_DIRECTIONS', 'PPI_SIZES'])


def collect_raw(loader, max_batches=None):
    """Collect RAW (un-normalized) PPI and flowstats tensors from the loader.

    Loader MUST be built with normalization_stats=None so we see raw values.
    Returns ppi_all (N, 3, 30) and flow_all (N, 44) as float64 numpy arrays.
    """
    ppi_list, flow_list = [], []
    n_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    for i, ((ppi_b, flow_b), _) in enumerate(tqdm(loader, total=n_batches, desc="collect raw")):
        if max_batches is not None and i >= max_batches:
            break
        ppi_list.append(ppi_b.numpy().astype(np.float64))
        flow_list.append(flow_b.numpy().astype(np.float64))
    ppi_all = np.concatenate(ppi_list, axis=0)
    flow_all = np.concatenate(flow_list, axis=0)
    return ppi_all, flow_all


def fit_ppi(ppi_all):
    """Clip + mask + fit ONE scalar StandardScaler per PPI channel (IPT, SIZE).

    ppi_all: (N, 3, 30) raw. Padding := DIR channel == 0.
    Returns (ppi_mean(3,30), ppi_std(3,30), clip_lo(3,), clip_hi(3,)) in dataloader layout.
    """
    N = ppi_all.shape[0]
    dir_ch = ppi_all[:, PPI_DIR_POS, :]                 # (N, 30)
    padding_mask = (dir_ch == 0)                        # (N, 30) True where padded

    # clip IPT and SIZE (in place on a copy)
    ipt = np.clip(ppi_all[:, PPI_IPT_POS, :], IPT_MIN, IPT_MAX)     # (N, 30)
    size = np.clip(ppi_all[:, PPI_SIZE_POS, :], PSIZES_MIN, PSIZES_MAX)

    # keep only NON-padded positions when fitting the scaler (upstream masks pads to NaN)
    valid = ~padding_mask
    ipt_valid = ipt[valid]        # 1-D over all non-padded (flow, position) pairs
    size_valid = size[valid]

    ipt_mean, ipt_std = float(ipt_valid.mean()), float(ipt_valid.std(ddof=0))
    size_mean, size_std = float(size_valid.mean()), float(size_valid.std(ddof=0))

    # broadcast the per-channel scalar over the 30 positions. DIR row = identity
    # (mean 0, std 1) so the raw direction channel passes through unchanged.
    ppi_mean = np.zeros((3, MAX_PACKETS), dtype=np.float32)
    ppi_std = np.ones((3, MAX_PACKETS), dtype=np.float32)
    ppi_mean[PPI_IPT_POS, :] = ipt_mean
    ppi_std[PPI_IPT_POS, :] = ipt_std
    ppi_mean[PPI_SIZE_POS, :] = size_mean
    ppi_std[PPI_SIZE_POS, :] = size_std
    # DIR row already 0/1.

    clip_lo = np.array([IPT_MIN, -np.inf, PSIZES_MIN], dtype=np.float32)
    clip_hi = np.array([IPT_MAX, np.inf, PSIZES_MAX], dtype=np.float32)

    stats_report = {
        'ipt_mean': ipt_mean, 'ipt_std': ipt_std,
        'size_mean': size_mean, 'size_std': size_std,
        'n_valid_ipt': int(ipt_valid.size), 'n_total': int(N * MAX_PACKETS),
        'pad_frac': float(padding_mask.mean()),
    }
    return ppi_mean, ppi_std, clip_lo, clip_hi, stats_report


def fit_flowstats(flow_all):
    """Per-feature clip to [0, 0.99-quantile] then RobustScaler (median/IQR).

    flow_all: (N, 44) raw. Returns (median(44,), iqr(44,), clip_lo(44,), clip_hi(44,)).
    """
    clip_hi = np.quantile(flow_all, q=FLOWSTATS_QUANTILE_CLIP, axis=0)   # (44,)
    clip_lo = np.zeros(N_FLOWSTATS, dtype=np.float64)                    # upstream min=0

    clipped = np.clip(flow_all, clip_lo, clip_hi)                        # (N, 44)

    median = np.median(clipped, axis=0)
    p25 = np.percentile(clipped, 25, axis=0)
    p75 = np.percentile(clipped, 75, axis=0)
    iqr = p75 - p25
    # sklearn RobustScaler guards against zero-scale features (constant / one-hot):
    # a zero IQR would blow up division; upstream leaves scale=1 there.
    iqr = np.where(iqr <= 0, 1.0, iqr)

    return (median.astype(np.float32), iqr.astype(np.float32),
            clip_lo.astype(np.float32), clip_hi.astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description="Compute clip+mask normalization stats (upstream parity)")
    ap.add_argument("--dataset-root", default="/home/anatbr/dataset/CESNET-TLS-Year22_v2")
    ap.add_argument("--weeks", nargs="+", default=None,
                    help="Weeks to fit on (e.g. WEEK-2022-01). Default: all weeks (matches legacy stats).")
    ap.add_argument("--sample-frac", type=float, default=0.01,
                    help="Fraction sampled per parquet (default 0.01, matches legacy stats file).")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--output", required=True, help="Output .npz path (e.g. .../normalization_stats_clipmask.npz)")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    with open(root / "label_mapping.json") as f:
        label_mapping = json.load(f)
    print(f"Loaded {len(label_mapping)} classes")

    if args.weeks:
        week_dirs = [root / w for w in args.weeks]
    else:
        week_dirs = sorted(root.glob("WEEK-*"))
    parquet_files = []
    for wd in week_dirs:
        parquet_files.extend(sorted(wd.glob("**/*.parquet")))
    print(f"Found {len(parquet_files)} parquet files across {len(week_dirs)} weeks")
    assert parquet_files, "no parquet files found"

    # RAW loader (normalization_stats=None) so we fit on un-normalized values.
    loader = create_parquet_loader(
        parquet_files=[str(f) for f in parquet_files],
        label_mapping=label_mapping,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        data_sample_frac=args.sample_frac,
        normalization_stats=None,
    )
    print(f"Dataset size: {len(loader.dataset)} samples, {len(loader)} batches")

    ppi_all, flow_all = collect_raw(loader, max_batches=args.max_batches)
    print(f"Collected raw PPI {ppi_all.shape}, flowstats {flow_all.shape}")

    ppi_mean, ppi_std, ppi_clip_lo, ppi_clip_hi, rep = fit_ppi(ppi_all)
    fs_mean, fs_std, fs_clip_lo, fs_clip_hi = fit_flowstats(flow_all)

    print("\n== PPI (clip+mask, per-channel scalar) ==")
    print(f"  IPT : clip[{IPT_MIN},{IPT_MAX}]  mean={rep['ipt_mean']:.4e} std={rep['ipt_std']:.4e}")
    print(f"  SIZE: clip[{PSIZES_MIN},{PSIZES_MAX}]  mean={rep['size_mean']:.4e} std={rep['size_std']:.4e}")
    print(f"  DIR : raw (identity)")
    print(f"  padding fraction (DIR==0): {rep['pad_frac']:.4f}  "
          f"(fit on {rep['n_valid_ipt']}/{rep['n_total']} non-padded positions)")
    print("\n== Flowstats (clip q=0.99 + RobustScaler median/IQR) ==")
    print(f"  clip_hi[:8]={np.array2string(fs_clip_hi[:8], precision=3)}")
    print(f"  median[:8] ={np.array2string(fs_mean[:8], precision=3)}")
    print(f"  iqr[:8]    ={np.array2string(fs_std[:8], precision=3)}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        ppi_mean=ppi_mean.astype(np.float32),
        ppi_std=ppi_std.astype(np.float32),
        flowstats_mean=fs_mean.astype(np.float32),
        flowstats_std=fs_std.astype(np.float32),
        ppi_clip_lo=ppi_clip_lo.astype(np.float32),
        ppi_clip_hi=ppi_clip_hi.astype(np.float32),
        flowstats_clip_lo=fs_clip_lo.astype(np.float32),
        flowstats_clip_hi=fs_clip_hi.astype(np.float32),
        ppi_channel_names=PPI_CHANNEL_NAMES,
        recipe=np.array(
            "upstream-clipmask: IPT clip[0,65000] std-scale; SIZE clip[1,1500] std-scale; "
            "DIR raw; pad(DIR==0) masked-in-fit/zeroed-at-load; "
            "flowstats clip[0,q0.99] RobustScaler(median,IQR)"
        ),
        n_samples=int(ppi_all.shape[0]),
    )
    print(f"\nSaved clip+mask stats to: {args.output}")


if __name__ == "__main__":
    main()
