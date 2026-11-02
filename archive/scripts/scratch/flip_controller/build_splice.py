#!/usr/bin/env python
"""Fully-controlled sanity regime: SPLICE two existing streams into one
'background' trace with a KNOWN crossover W*.

  weeks 17..W*-1 : TENT (negative transfer, worse than static)
  weeks W*..52   : DANN (~at/above static)

Saved in the SAME npz schema as the static dir (subsampled to static's
embedding_indices so per-week samples match the flip harness).
"""
import os
import numpy as np
from sklearn.metrics import f1_score

REPO = "/home/anatbr/students/noamshakedc/da4etc"
STATIC = os.path.join(REPO, "results/inference_auditfix/week_16_vanilla_bs64")
TENT = os.path.join(REPO, "results/inference_auditfix/week_16_tent_bs256")
DANN = os.path.join(REPO, "results/inference/dann_fwd_w16_diagonal")
OUT_ROOT = os.path.join(REPO, "results/critics_repro/flip/streams")
NCLASS = 180
WSTAR = 30


def mf1(t, p):
    return f1_score(t, p, labels=np.arange(NCLASS), average="macro", zero_division=0)


def main():
    out = os.path.join(OUT_ROOT, f"splice_cross{WSTAR}")
    os.makedirs(out, exist_ok=True)
    rows = []
    for w in range(17, 53):
        zs = np.load(os.path.join(STATIC, f"WEEK-2022-{w:02d}.npz"))
        idx = zs["embedding_indices"]
        src = TENT if w < WSTAR else DANN
        zz = np.load(os.path.join(src, f"WEEK-2022-{w:02d}.npz"))
        true = zz["true_labels"][idx].astype(np.int64)
        pred = zz["pred_labels"][idx].astype(np.int64)
        softmax = zz["softmax"][idx].astype(np.float32)
        emb = zs["embeddings"].astype(np.float32)  # static embeddings for the subsample
        np.savez_compressed(
            os.path.join(out, f"WEEK-2022-{w:02d}.npz"),
            true_labels=true, pred_labels=pred, softmax=softmax,
            embedding_indices=np.arange(len(true), dtype=np.int64),
            embeddings=emb,
        )
        s = mf1(zs["true_labels"][idx], zs["pred_labels"][idx])
        rows.append((w, s, mf1(true, pred), "TENT" if w < WSTAR else "DANN"))
        print(f"W{w:02d} [{rows[-1][3]}] static={s:.4f} splice={rows[-1][2]:.4f}", flush=True)
    np.save(os.path.join(out, "_f1curve.npy"),
            np.array([(r[0], r[1], r[2]) for r in rows]))
    print("SAVED", out, "WSTAR", WSTAR)


if __name__ == "__main__":
    main()
