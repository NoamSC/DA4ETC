#!/usr/bin/env python
"""
SimpleShot in the FULL joint repair — the collateral-damage check.
==================================================================

The bake-off harness repairs one class at a time, so it cannot see whether SimpleShot's
recall gain comes at the expense of NEIGHBOUR classes in a real joint decision. This runs
the exact joint_repair_allflagged pipeline (global NCM over all 180 classes, all flagged
classes repaired together, stable-class poaching check) but with SimpleShot features:
every embedding is centered by the source-week mean and L2-normalized before prototypes
and distances. The reported global/stable macro-F1 over 180 classes therefore INCLUDES any
collateral. Compare its year_mean.global_macroF1_180_after to the plain-NCM joint baseline
(results/repair/joint_repair_allflagged_v01: before 0.5603 -> after 0.6008).

    python scripts/analysis/joint_repair_simpleshot.py [--quick]
Output: results/repair/joint_repair_simpleshot_v01/metrics.json
"""
import os, sys
ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
os.environ.setdefault("JR_OUT_RES", os.path.join(ROOT, "results/repair/joint_repair_simpleshot_v01"))
import numpy as np
import few_shot_repair_loop as F
import joint_repair_allflagged as jr

# SimpleShot transform: center by the SOURCE-week sample mean (base mean), then L2-normalize.
_raw_src, _ = F.load_week_embeddings(jr.REF_WEEK)
CENTER = _raw_src.mean(axis=0)
_orig = F.load_week_embeddings


def _simpleshot_load(week):
    emb, lab = _orig(week)
    emb = emb - CENTER
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    return emb, lab


F.load_week_embeddings = _simpleshot_load   # every joint-repair embedding read is now SimpleShot
jr._EMB_CACHE.clear()

if __name__ == "__main__":
    print(f"SimpleShot joint repair (center={CENTER.shape}, source wk{jr.REF_WEEK}) -> {jr.OUT_RES}")
    jr.main()
