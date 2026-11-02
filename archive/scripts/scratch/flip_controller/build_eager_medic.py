#!/usr/bin/env python
"""Build an 'eager MEDIC' background stream: final-layer LR head refit on an
ACCUMULATING paid bank, eager from week 17 with a tiny bank and no warmup.

Produces per-week npz in the SAME schema as the static dir so the flip harness
can consume it. Sweeps K in {1,2,3,5} (+ optional source-warmup variant).
"""
import os, sys, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

REPO = "/home/anatbr/students/noamshakedc/da4etc"
STATIC_DIR = os.path.join(REPO, "results/inference_auditfix/week_16_vanilla_bs64")
OUT_ROOT = os.path.join(REPO, "results/critics_repro/flip/streams")
SOURCE_WEEK = 16
EVAL_WEEKS = list(range(17, 53))
NCLASS = 180


def load_sub(week, d=STATIC_DIR):
    z = np.load(os.path.join(d, f"WEEK-2022-{week:02d}.npz"))
    idx = z["embedding_indices"]
    return {
        "emb": z["embeddings"].astype(np.float32),
        "true": z["true_labels"][idx].astype(np.int64),
        "pred": z["pred_labels"][idx].astype(np.int64),
        "idx": idx.astype(np.int64),
    }


def macro_f1(true, pred):
    return f1_score(true, pred, labels=np.arange(NCLASS), average="macro", zero_division=0)


def sample_bank_indices(true, K, rng):
    """Return row indices: up to K per class (seeded)."""
    picks = []
    for c in np.unique(true):
        rows = np.where(true == c)[0]
        if len(rows) > K:
            rows = rng.choice(rows, size=K, replace=False)
        picks.append(rows)
    return np.concatenate(picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--warmup", action="store_true",
                    help="pre-seed bank with source-week-16 labels")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tag = f"eager_medic_K{args.K}" + ("_warm" if args.warmup else "")
    out_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(out_dir, exist_ok=True)

    # preload eval weeks
    weeks = {w: load_sub(w) for w in EVAL_WEEKS}

    # accumulating bank: store (emb, label) arrays
    bank_emb = []
    bank_lab = []

    if args.warmup:
        src = load_sub(SOURCE_WEEK)
        rng0 = np.random.default_rng(args.seed + 1000)
        bi = sample_bank_indices(src["true"], args.K, rng0)
        bank_emb.append(src["emb"][bi]); bank_lab.append(src["true"][bi])

    rows = []
    for w in EVAL_WEEKS:
        wd = weeks[w]
        # add this week's paid sample to the accumulating bank
        rng = np.random.default_rng(args.seed + w)
        bi = sample_bank_indices(wd["true"], args.K, rng)
        bank_emb.append(wd["emb"][bi]); bank_lab.append(wd["true"][bi])

        Xb = np.concatenate(bank_emb); yb = np.concatenate(bank_lab)
        classes = np.unique(yb)

        scaler = StandardScaler().fit(Xb)
        Xbs = scaler.transform(Xb)
        clf = LogisticRegression(
            multi_class="multinomial", class_weight="balanced",
            max_iter=200, C=1.0, n_jobs=-1)
        clf.fit(Xbs, yb)

        Xe = scaler.transform(wd["emb"])
        proba = clf.predict_proba(Xe)  # [n, len(classes)]
        # expand to 180
        softmax = np.zeros((Xe.shape[0], NCLASS), dtype=np.float32)
        softmax[:, classes] = proba.astype(np.float32)
        pred = softmax.argmax(1).astype(np.int64)
        true = wd["true"]

        f1_eager = macro_f1(true, pred)
        f1_static = macro_f1(true, wd["pred"])

        np.savez_compressed(
            os.path.join(out_dir, f"WEEK-2022-{w:02d}.npz"),
            true_labels=true, pred_labels=pred, softmax=softmax,
            embedding_indices=np.arange(len(true), dtype=np.int64),
            embeddings=wd["emb"],
        )
        rows.append((w, f1_static, f1_eager, len(yb), len(classes)))
        print(f"W{w:02d} static={f1_static:.4f} eager={f1_eager:.4f} "
              f"bank={len(yb)} cls={len(classes)}", flush=True)

    arr = np.array([(r[0], r[1], r[2]) for r in rows])
    np.save(os.path.join(out_dir, "_f1curve.npy"), arr)
    print("SAVED", out_dir)


if __name__ == "__main__":
    main()
