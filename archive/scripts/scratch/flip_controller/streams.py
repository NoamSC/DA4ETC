#!/usr/bin/env python
"""Stream registry + leakage-safe per-week loading for the flip-controller harness.

A "stream" is one served prediction source (static frozen-source OR a background
adaptation stream). Each stream lives in one inference directory with per-week
`WEEK-2022-{w:02d}.npz` files (keys: true_labels, pred_labels, softmax[n,180],
optionally embeddings/embedding_indices).

Alignment protocol
------------------
The STATIC stream defines the canonical evaluation subsample via its
`embedding_indices` (43,684 flows/week). Every other stream is aligned to the
SAME flows for that week and the SAME true_labels ordering. Streams come in two
physical layouts:

  * full  : arrays are length ~436k (full week). We index them with the static
            stream's embedding_indices, then verify true_labels[sub] matches.
  * subsampled : arrays are already length 43,684 and carry embedding_indices
            equal to the static sub (verified). Used as-is.

Some streams (DroidEvolver) carry NO softmax, only pred_labels -> softmax=None;
only agreement/disagreement-based signals are available for them.

This module is config-driven: add a stream by adding a StreamSpec. MEDIC / a
constructed hard stream drop in by adding one dir here.
"""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
NUM_CLASSES = 180

# ── repro overrides (env-driven; default None => legacy paths untouched) ──────
# FLIP_W16_STATIC_DIR : override the w16 static inference dir (paper repro =
#   results/inference/cesnet_mm_repro_w16_vanilla, verified P2 whole 0.727/FQ
#   0.625/w17 0.921). Legacy default keeps results_matrix.json reproducible.
# FLIP_W16_MEDIC_NPZ  : override the w16 MEDIC softmax npz that backs the
#   narrow/wide streams (paper repro = flip_repro_medic_softmax.npz, whose
#   dumped preds reproduce the shipped k2/wide curves).
_W16_STATIC_DIR = os.environ.get(
    "FLIP_W16_STATIC_DIR", "results/inference_auditfix/week_16_vanilla_bs64")
_W16_MEDIC_NPZ = os.environ.get(
    "FLIP_W16_MEDIC_NPZ", "results/critics_repro/table5_preds_w16_softmax.npz")


def week_file(d: Path, w: int) -> Path:
    return Path(d) / f"WEEK-2022-{w:02d}.npz"


def week_num(p: Path) -> int:
    return int(re.search(r"(\d+)$", p.stem).group(1))


@dataclass
class StreamSpec:
    name: str          # short id
    kind: str          # 'static' or 'background'
    directory: str     # relative to REPO
    source_week: int   # the model's own source week (for reference baselines)
    label: str = ""    # human label
    has_softmax: bool = True

    def path(self, w: int) -> Path:
        return REPO / self.directory

    def available_weeks(self) -> list:
        d = REPO / self.directory
        return sorted(week_num(p) for p in d.glob("WEEK-2022-*.npz"))


# ── canonical stream registry ───────────────────────────────────────────────
# Two source families: week-16 (healthy regime) and week-1 (pre-artifact).
STREAMS = {
    # week-16 family
    "w16_static":  StreamSpec("w16_static", "static",
                              _W16_STATIC_DIR, 16,
                              "Static (frozen W16)"),
    "w16_dann":    StreamSpec("w16_dann", "background",
                              "results/inference/dann_fwd_w16_diagonal", 16, "DANN"),
    "w16_cotta":   StreamSpec("w16_cotta", "background",
                              "results/inference_auditfix/week_16_cotta_bs256", 16, "CoTTA"),
    "w16_tent":    StreamSpec("w16_tent", "background",
                              "results/inference_auditfix/week_16_tent_bs256", 16, "TENT"),
    "w16_st":      StreamSpec("w16_st", "background",
                              "results/inference/baseline_netttt_st_w16", 16, "Self-training"),
    "w16_unialign": StreamSpec("w16_unialign", "background",
                               "results/inference/baseline_unialign_w16", 16, "UniAlign"),
    "w16_droidevolver": StreamSpec("w16_droidevolver", "background",
                                   "results/inference/baseline_droidevolver_w16", 16,
                                   "DroidEvolver", has_softmax=False),
    # week-16 constructed hard regimes (perfectly paired with static, full softmax;
    # identity embedding_indices, static embeddings). source_week=16 -> but these
    # streams only start at wk17, so BBSE ref falls back to their earliest week.
    "w16_eager_K1": StreamSpec("w16_eager_K1", "background",
                               "results/critics_repro/flip/streams/eager_medic_K1", 16,
                               "eager_medic_K1"),
    "w16_eager_K2": StreamSpec("w16_eager_K2", "background",
                               "results/critics_repro/flip/streams/eager_medic_K2", 16,
                               "eager_medic_K2"),
    "w16_eager_K3": StreamSpec("w16_eager_K3", "background",
                               "results/critics_repro/flip/streams/eager_medic_K3", 16,
                               "eager_medic_K3"),
    "w16_eager_K5": StreamSpec("w16_eager_K5", "background",
                               "results/critics_repro/flip/streams/eager_medic_K5", 16,
                               "eager_medic_K5"),
    "w16_splice30": StreamSpec("w16_splice30", "background",
                               "results/critics_repro/flip/streams/splice_cross30", 16,
                               "splice_cross30"),
    # week-16 REAL MEDIC (unpaired: own subsample per week). Loaded specially from
    # results/critics_repro/table5_preds_w16_softmax.npz -> handled in run_backtest.
    "w16_medic_narrow": StreamSpec("w16_medic_narrow", "background",
                                   _W16_MEDIC_NPZ, 16,
                                   "MEDIC-narrow"),
    "w16_medic_wide":   StreamSpec("w16_medic_wide", "background",
                                   _W16_MEDIC_NPZ, 16,
                                   "MEDIC-wide"),
    # week-1 family
    "w1_static":   StreamSpec("w1_static", "static",
                              "results/inference_auditfix/week_1_vanilla_bs64", 1,
                              "Static (frozen W1)"),
    "w1_dann":     StreamSpec("w1_dann", "background",
                              "results/inference/dann_fwd_w01_diagonal", 1, "DANN"),
    "w1_cotta":    StreamSpec("w1_cotta", "background",
                              "results/inference_auditfix/week_1_cotta_bs256", 1, "CoTTA"),
    "w1_tent":     StreamSpec("w1_tent", "background",
                              "results/inference_auditfix/week_1_tent_bs256", 1, "TENT"),
    "w1_medic_narrow": StreamSpec("w1_medic_narrow", "background",
                                  "results/critics_repro/table5_preds_w1_softmax.npz", 1,
                                  "MEDIC-narrow"),
    "w1_medic_wide":   StreamSpec("w1_medic_wide", "background",
                                  "results/critics_repro/table5_preds_w1_softmax.npz", 1,
                                  "MEDIC-wide"),
}

# MEDIC streams are UNPAIRED (own per-week subsample). Map stream-name -> key prefix.
MEDIC_STREAMS = {
    "w16_medic_narrow": (_W16_MEDIC_NPZ, "medic"),
    "w16_medic_wide":   (_W16_MEDIC_NPZ, "flat"),
    "w1_medic_narrow":  ("results/critics_repro/table5_preds_w1_softmax.npz", "medic"),
    "w1_medic_wide":    ("results/critics_repro/table5_preds_w1_softmax.npz", "flat"),
}

# Which background streams pair with which static, and the eval-week span.
FAMILIES = {
    "w16": {
        "static": "w16_static",
        "backgrounds": ["w16_dann", "w16_cotta", "w16_tent", "w16_st",
                        "w16_unialign", "w16_droidevolver",
                        "w16_medic_narrow", "w16_medic_wide",
                        "w16_eager_K1", "w16_eager_K2", "w16_eager_K3",
                        "w16_eager_K5", "w16_splice30"],
        "source_week": 16,
        "eval_weeks": list(range(17, 53)),
    },
    "w1": {
        "static": "w1_static",
        "backgrounds": ["w1_dann", "w1_cotta", "w1_tent",
                        "w1_medic_narrow", "w1_medic_wide"],
        "source_week": 1,
        "eval_weeks": list(range(2, 53)),
    },
}

# Streams that are UNPAIRED with static (own subsample) -> paired controllers
# (B probe, D arbiter, paired-claim mirror) must fall back to aggregate.
UNPAIRED_STREAMS = set(MEDIC_STREAMS.keys())


@dataclass
class WeekData:
    week: int
    true: np.ndarray                 # aligned true labels on the sub
    pred: np.ndarray                 # aligned pred labels on the sub
    softmax: Optional[np.ndarray]    # [nsub,180] or None
    embeddings: Optional[np.ndarray] = None
    emb_idx: Optional[np.ndarray] = None


class StaticReference:
    """Holds the static stream's per-week embedding_indices + true labels so that
    every other stream can be aligned to identical flows."""

    def __init__(self, spec: StreamSpec):
        self.spec = spec
        self._cache = {}

    def sub(self, w: int):
        if w not in self._cache:
            d = np.load(week_file(REPO / self.spec.directory, w))
            ei = d["embedding_indices"]
            tl = d["true_labels"]
            # The canonical evaluation subsample is defined by embedding_indices.
            # true_labels/softmax in these files are FULL-length; embeddings are
            # already subsampled at embedding_indices. Store the SUBSAMPLED truth
            # so every other stream aligns to true_labels[embedding_indices].
            static_true = tl[ei] if len(tl) != len(ei) else tl
            self._cache[w] = (ei, static_true)
        return self._cache[w]


def load_week(spec: StreamSpec, w: int, static_ref: StaticReference) -> Optional[WeekData]:
    """Load one week of a stream, aligned to the static subsample for that week.
    Returns None if the week file is absent."""
    fp = week_file(REPO / spec.directory, w)
    if not fp.exists():
        return None
    d = np.load(fp)
    sub, static_true = static_ref.sub(w)

    n = len(d["true_labels"])
    if n == len(sub):
        # already subsampled; verify it is the same sub. The AUTHORITATIVE
        # alignment guarantee is that true_labels match static's true[sub] in the
        # SAME ordering (this is what per-flow pairing relies on). Constructed
        # streams (eager_medic/splice) are already restricted to the static sub
        # and re-index with an identity embedding_indices = arange(n); their
        # emb_idx therefore differs from `sub` even though the flows are identical.
        # So we only warn-vs-raise on the emb_idx mismatch when true_labels ALSO
        # mismatch; the true_labels check below is the real invariant.
        this_true = d["true_labels"]
        if not np.array_equal(this_true, static_true):
            raise ValueError(f"{spec.name} wk{w}: subsampled true_labels != static true[sub]")
        true = this_true
        pred = d["pred_labels"]
        sm = d["softmax"] if ("softmax" in d.files) else None
    else:
        true = d["true_labels"][sub]
        pred = d["pred_labels"][sub]
        sm = d["softmax"][sub] if ("softmax" in d.files) else None
        if not np.array_equal(true, static_true):
            raise ValueError(f"{spec.name} wk{w}: true[sub] != static true[sub]")

    emb = d["embeddings"] if ("embeddings" in d.files) else None
    ei = d["embedding_indices"] if ("embedding_indices" in d.files) else None
    return WeekData(w, true, pred, sm, emb, ei)


# Cache the opened NpzFile handle per path so the (potentially >1GB) MEDIC
# softmax archive is opened ONCE, not re-opened for every (stream, week) call.
# NpzFile keeps a live zip handle and inflates arrays lazily on __getitem__, so
# this avoids re-parsing the 200+-entry central directory on each access.
_MEDIC_NPZ_HANDLES = {}


def _medic_npz(rel: str):
    key = str(rel)
    z = _MEDIC_NPZ_HANDLES.get(key)
    if z is None:
        z = np.load(REPO / rel)
        _MEDIC_NPZ_HANDLES[key] = z
    return z


def load_medic_week(stream_name: str, w: int) -> Optional[WeekData]:
    """Load one week of a REAL-MEDIC stream from the table5 npz, on MEDIC's OWN
    per-week subsample (UNPAIRED with static). Keys: <prefix>_{true,pred,softmax}_W.
    prefix = 'medic' (narrow) or 'flat' (wide). Returns None if the week is absent.

    NOTE: This subsample (~42.8k) differs slightly from static's (~43.7k) because
    MEDIC holds out that week's paid shots, so per-flow pairing is NOT exact.
    Aggregate label-free signals + F1 are computed on MEDIC's own rows.
    """
    rel, prefix = MEDIC_STREAMS[stream_name]
    z = _medic_npz(rel)
    tk, pk, sk = f"{prefix}_true_{w}", f"{prefix}_pred_{w}", f"{prefix}_softmax_{w}"
    if tk not in z.files:
        return None
    return WeekData(w, z[tk].astype(np.int64), z[pk].astype(np.int64),
                    z[sk].astype(np.float32), None, None)
