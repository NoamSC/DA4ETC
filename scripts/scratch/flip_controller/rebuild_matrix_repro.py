#!/usr/bin/env python
"""REPRO driver for the flip-controller backtest on the PAPER's new-backbone
version (fixes a version bug: the prior backtest used the WRONG data version).

Correct streams (all verified against paper tab:maint):
  * STATIC  = results/inference/cesnet_mm_repro_w16_vanilla   (P2 whole 0.727 /
              FQ 0.625 / w17 0.921 on the embedding_indices subsample)
  * MEDIC-narrow = flip_repro_medic_softmax.npz 'medic_*'  (k2 BBSE+accum:
              whole 0.773 / FQ 0.735 / w17 0.870)
  * MEDIC-wide   = flip_repro_medic_softmax.npz 'flat_*'   (flat_bbse_pred:
              whole 0.808 / FQ 0.786 / w17 0.872)

We reuse rebuild_matrix.run() verbatim (same leakage-safe controllers: always-
static, always-bg, oracle-flip, oracle-envelope, A proxy family, B ab-budget,
C changepoint, D disagreement arbiter, H hybrid BBSE-veto AND arbiter, commit-
once, causal baselines) but:
  * point the w16 static + MEDIC streams at the repro artifacts (env overrides
    consumed inside streams.py),
  * restrict STREAM_KEYS to streams that ALIGN to the repro static subsample
    (MEDIC-narrow/wide UNPAIRED + the constructed eager/splice streams, which
    were built on the same repro subsample). The OLD DANN/CoTTA/TENT/ST/UniAlign
    /DroidEvolver dirs live on a DIFFERENT subsample and are out of scope here,
  * write results_matrix_repro.json (NOT results_matrix.json) + repro traces.

RUN (CPU-only; foreground or cpu-killable, NO --gres):
  export FLIP_W16_STATIC_DIR=results/inference/cesnet_mm_repro_w16_vanilla
  export FLIP_W16_MEDIC_NPZ=results/critics_repro/flip_repro_medic_softmax.npz
  export FLIP_MATRIX_NAME=results_matrix_repro.json
  export FLIP_MIRROR_NAME=mirror_validation_repro.json
  export FLIP_TRACE_SUFFIX=_repro
  python scripts/scratch/flip_controller/rebuild_matrix_repro.py
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ── force the repro stream paths + output names BEFORE importing the driver ──
os.environ.setdefault("FLIP_W16_STATIC_DIR",
                      "results/inference/cesnet_mm_repro_w16_vanilla")
os.environ.setdefault("FLIP_W16_MEDIC_NPZ",
                      "results/critics_repro/flip_repro_medic_softmax.npz")
os.environ.setdefault("FLIP_MATRIX_NAME", "results_matrix_repro.json")
os.environ.setdefault("FLIP_MIRROR_NAME", "mirror_validation_repro.json")
os.environ.setdefault("FLIP_TRACE_SUFFIX", "_repro")

import rebuild_matrix as RM  # noqa: E402  (env must be set first)

# Restrict to streams that share the repro static subsample. MEDIC (narrow/wide)
# is UNPAIRED (own npz, own subsample) so it is always safe; the constructed
# eager/splice streams were built on the SAME repro subsample and align.
RM.STREAM_KEYS = {
    "medic_narrow": "w16_medic_narrow",
    "medic_wide":   "w16_medic_wide",
    "eager_K1":     "w16_eager_K1",
    "eager_K2":     "w16_eager_K2",
    "eager_K3":     "w16_eager_K3",
    "eager_K5":     "w16_eager_K5",
    "splice30":     "w16_splice30",
}


if __name__ == "__main__":
    RM.run()
