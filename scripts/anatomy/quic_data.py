"""CESNET-QUICEXT-25 inputs for the multimodal backbone (Multimodal_CESNET, unchanged).

Feature set (same layout as the TLS-Year22 loader, data_utils/cesnet_dataloader.py):
  PPI (3, 30): channels IPT (ms), DIR (+-1, 0 = padding), SIZE (bytes); QUIC PPI also
      counts QUIC ACK packets (datazoo note). No PUSH flag (QUIC has none; the TLS
      loader does not use it either).
  flowstats (44): BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION, PPI_LEN,
      PPI_DURATION, PPI_ROUNDTRIPS, PHIST_SRC_SIZES (8), PHIST_DST_SIZES (8),
      PHIST_SRC_IPT (8), PHIST_DST_IPT (8), and 4 end-reason indicators built from the
      single IANA FLOW_END_REASON code: 1 idle -> IDLE, 2 active -> ACTIVE,
      3 end-of-flow -> END, anything else (4 forced, 5 lack of resources) -> OTHER.
  Not used: TCP flags (absent in QUIC; the TLS multimodal model does not use them
  either), QUIC handshake fields (SNI = label source; user agent / TLS extensions /
  version are kept as metadata for the taxonomy and lab sessions, not as inputs).
Normalization: the clip+mask recipe of scripts/data_prep/compute_normalization_stats_clipmask.py
  (IPT clip [0, 65000], SIZE clip [1, 1500], one scalar mean/std per channel over
  non-padded positions, DIR raw; flowstats clip [0, q99] then median / IQR), fit on
  the source week's train split, stored with the same keys as the TLS stats file.
"""
import os

import numpy as np
import pyarrow.parquet as pq

FS8 = ['BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION', 'PPI_LEN', 'PPI_DURATION', 'PPI_ROUNDTRIPS']
PHIST = ['PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PHIST_SRC_IPT', 'PHIST_DST_IPT']
SRC_WEEK = '2024-W41'
SRC_RUN = os.environ.get('QUIC_SRC_RUN') or 'source_final'   # QUIC source for the paper (14 Nov; provenance in results/anatomy/quic/source_final/provenance.json); env QUIC_SRC_RUN overrides it for one job (source-extension runs only)
META = ['ROWKEY', 'QUIC_SNI', 'DST_ASN', 'FP_EXT', 'FP_CLIENT', 'QUIC_USER_AGENT', 'QUIC_VERSION', 'TIME_FIRST']
IPT_MIN, IPT_MAX, SIZE_MIN, SIZE_MAX = 0.0, 65000.0, 1.0, 1500.0


def _fixed_lists(col, n):
    arr = col.combine_chunks()
    off = arr.offsets.to_numpy()
    val = arr.values.to_numpy()
    ln = np.minimum(np.diff(off), n)
    out = np.zeros((len(off) - 1, n), np.float32)
    for j in range(n):
        m = ln > j
        out[m, j] = val[off[:-1][m] + j]
    return out


def ppi_array(col):
    """[[IPT],[DIR],[SIZE]] per row -> (n, 3, 30) float32, zero-padded."""
    arr = col.combine_chunks()
    outer = arr.offsets.to_numpy()
    inner = arr.values
    ioff = inner.offsets.to_numpy()
    vals = inner.values.to_numpy()
    n = len(outer) - 1
    assert np.all(np.diff(outer) == 3), 'PPI must hold exactly 3 channels per flow'
    out = np.zeros((n, 3, 30), np.float32)
    for ch in range(3):
        idx = outer[:-1] + ch
        st, en = ioff[idx], ioff[idx + 1]
        ln = np.minimum(en - st, 30)
        for j in range(30):
            m = ln > j
            out[m, ch, j] = vals[st[m] + j]
    return out


def load_split(path, meta=True):
    cols = ['PPI'] + FS8 + PHIST + ['FLOW_END_REASON'] + (META if meta else [])
    t = pq.read_table(path, columns=cols)
    ppi = ppi_array(t['PPI'])
    fs8 = np.stack([t[c].to_numpy().astype(np.float32) for c in FS8], 1)
    ph = np.concatenate([_fixed_lists(t[c], 8) for c in PHIST], 1)
    er = t['FLOW_END_REASON'].to_numpy()
    er4 = np.stack([er == 1, er == 2, er == 3, ~np.isin(er, [1, 2, 3])], 1).astype(np.float32)
    out = dict(ppi=ppi, fs=np.concatenate([fs8, ph, er4], 1))
    if meta:
        for c in META:
            out[c] = t[c].to_numpy(zero_copy_only=False)
    return out


def fit_norm_stats(ppi, fs):
    """Clip+mask recipe; returns a dict with the TLS stats-file keys."""
    pad = ppi[:, 1, :] == 0
    ipt = np.clip(ppi[:, 0, :], IPT_MIN, IPT_MAX)[~pad]
    size = np.clip(ppi[:, 2, :], SIZE_MIN, SIZE_MAX)[~pad]
    ppi_mean = np.zeros((3, 30), np.float32)
    ppi_std = np.ones((3, 30), np.float32)
    ppi_mean[0], ppi_std[0] = ipt.mean(), ipt.std()
    ppi_mean[2], ppi_std[2] = size.mean(), size.std()
    hi = np.quantile(fs, 0.99, axis=0).astype(np.float32)
    lo = np.zeros(fs.shape[1], np.float32)
    fc = np.clip(fs, lo, hi)
    med = np.median(fc, axis=0).astype(np.float32)
    iqr = (np.quantile(fc, 0.75, axis=0) - np.quantile(fc, 0.25, axis=0)).astype(np.float32)
    iqr = np.where(iqr > 0, iqr, 1.0).astype(np.float32)
    return dict(ppi_mean=ppi_mean, ppi_std=ppi_std, flowstats_mean=med, flowstats_std=iqr,
                ppi_clip_lo=np.array([IPT_MIN, -np.inf, SIZE_MIN], np.float32),
                ppi_clip_hi=np.array([IPT_MAX, np.inf, SIZE_MAX], np.float32),
                flowstats_clip_lo=lo, flowstats_clip_hi=hi,
                ppi_channel_names=np.array(['IPT', 'DIR', 'SIZE']), recipe=np.array('clip_mask_quic'),
                n_samples=np.array(len(fs)))


def normalize(ppi, fs, st):
    """Numpy version of the TLS loader's clip+mask branch (vectorized)."""
    pad = ppi[:, 1, :] == 0
    p = np.minimum(np.maximum(ppi, st['ppi_clip_lo'].reshape(1, 3, 1)), st['ppi_clip_hi'].reshape(1, 3, 1))
    p = (p - st['ppi_mean'].reshape(1, 3, -1)) / (st['ppi_std'].reshape(1, 3, -1) + 1e-8)
    p = np.where(pad[:, None, :], 0.0, p).astype(np.float32)
    f = np.minimum(np.maximum(fs, st['flowstats_clip_lo']), st['flowstats_clip_hi'])
    f = ((f - st['flowstats_mean']) / (st['flowstats_std'] + 1e-8)).astype(np.float32)
    return p, f
