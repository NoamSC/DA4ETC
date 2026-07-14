#!/usr/bin/env python
"""
Build SYNTHETIC SPARSE-DRIFT forward streams on CESNET-TLS (frozen W16 source).

Motivation (results/critics/why_flat_beats_targeting.md + hparam_sweep_proxy.md):
on the REAL full-drift CESNET ~54% of applications drift each week, so detector-
targeted labeling is non-restrictive and flat random labeling wins. HYPOTHESIS:
when drift is SPARSE (only k applications drift), targeting the flagged apps beats
spreading the same budget flat. This script builds the synthetic streams that let
us trace the crossover k*.

Construction (faithful; reuses frozen-model cached flows; NO retraining):
  * Canonical protocol: all-180 macro-F1 on the 10% embedding subsample of
    results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-XX.npz
    (subsample = embedding_indices rows).
  * Degraded set: the 136 applications that actually degrade somewhere on the
    forward year, per build_flags_v5_w16.py's own supervision:
        present=(Ntrue>=30 & isfinite(f1_ref) & f1_ref>0),  drop=f1_ref-F1_true,
        degraded(c) = ANY forward week w in {17..52} with present & drop>0.15.
    (Panel: figs/isolation_w16/isolation_scores_cache.npz.)
  * For each sparsity level k, a fixed random drifted set S_k of k applications
    drawn from the degraded set, NESTED: S_5 subset S_15 subset S_30 subset S_60.
  * Synthetic week t (t in 17..52), on the subsample rows:
        { W16-source rows whose true_label NOT in S_k }   (never drift; reference)
      U { week-t rows whose true_label     IN  S_k }      (drift; real week-t flows)
    Each carried flow keeps its OWN source npz's frozen pred_labels, softmax,
    embeddings, true_labels.
  * WEEK-2022-16.npz written as the identity (pure W16 subsample) so the repair
    machinery's source-week reference (jr.load_week(16)) reads from this stream.

Saved npz format (per week, for both the repair machinery AND the eval copy):
  embeddings [N,600], true_labels [N], pred_labels [N], softmax [N,180],
  embedding_indices = arange(N)  -> so true_labels[idx]==true_labels and
  embeddings is already the (synthetic) subsample. This is exactly what
  few_shot_repair_loop.load_week_embeddings and the '[embedding_indices]'
  indexing in the repair scripts consume.

Also writes, per k:
  * S_k membership (drifted app ids).
  * A restricted flag matrix flags_v5_Sk.npz = (flags_v5 AND in S_k) -- the real
    v5 flags intersected with S_k -- for the TARGETED arm.

Output:
  results/inference/synth_sparse_k{K}/WEEK-2022-XX.npz  (K in 0,5,15,30,60,full)
  results/inference/synth_sparse_k{K}/meta.json         (S_k ids, flag file path)
  results/inference/synth_sparse_k{K}/flags_v5_Sk.npz   (targeted flags, k>0)

Run:  python scripts/scratch/build_synth_sparse.py
CPU-only, fast (a few minutes); can run on login node but prefer SLURM per policy.
"""
import json
import os
import sys

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
VAN = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
PANEL = os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
FLAGS_V5 = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")
REF_WEEK = 16
FWD = list(range(17, 53))
K_LEVELS = [5, 15, 30, 60]     # main levels
DRAW_SEED = 20260714           # fixed seed for the nested S_k draw


def load_van(w):
    """Load only what the eval + repair machinery consume (embeddings,
    true_labels, pred_labels on the subsample). softmax is intentionally NOT
    carried: neither the bank-refit repair nor the P2 eval reads it, and reading
    the full 354166x180 softmax per week is slow + fills the netapp quota."""
    d = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    return dict(
        emb=d["embeddings"].astype(np.float32),          # already the subsample
        lab=d["true_labels"][idx].astype(np.int64),
        pred=d["pred_labels"][idx].astype(np.int64),
    )


def degraded_set():
    z = np.load(PANEL, allow_pickle=True)
    wn = z["week_nums"]
    fwd_mask = wn > REF_WEEK
    F1t = z["F1_true"][fwd_mask]
    f1ref = z["f1_ref"]
    Nt = z["Ntrue"][fwd_mask]
    pres = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t
    deg = (pres & (drop > 0.15)).any(axis=0)
    # order degraded apps by worst forward drop (deterministic, informative) then draw
    worst_drop = np.where(pres, drop, -np.inf).max(axis=0)
    return np.where(deg)[0], worst_drop


def write_week(kdir, w, emb, lab, pred):
    np.savez(os.path.join(kdir, f"WEEK-2022-{w:02d}.npz"),
             embeddings=emb, true_labels=lab, pred_labels=pred,
             embedding_indices=np.arange(len(lab)))


def write_flags_meta(k, kdir, S_k, flags_v5):
    in_S = np.zeros(180, bool)
    if len(S_k):
        in_S[np.asarray(list(S_k), int)] = True
    f5_Sk = flags_v5["flags"] & in_S[None, :]
    flag_path = os.path.join(kdir, "flags_v5_Sk.npz")
    np.savez(flag_path, flags=f5_Sk, weeks=flags_v5["weeks"])
    json.dump({"k": k, "S_k": [int(c) for c in S_k], "flag_file": flag_path,
               "n_flagged_appweeks": int(f5_Sk.sum())},
              open(os.path.join(kdir, "meta.json"), "w"), indent=2)
    return int(f5_Sk.sum())


def main():
    deg, worst = degraded_set()
    print(f"degraded set: {len(deg)} applications", flush=True)
    flags_v5 = np.load(FLAGS_V5)

    # nested draw: shuffle the degraded ids once, take prefixes.
    rng = np.random.default_rng(DRAW_SEED)
    order = deg[rng.permutation(len(deg))]
    S = {k: sorted(order[:k].tolist()) for k in K_LEVELS}
    S["full"] = sorted(deg.tolist())
    S[0] = []
    # verify nesting
    for a, b in zip(K_LEVELS, K_LEVELS[1:]):
        assert set(S[a]).issubset(set(S[b])), f"S_{a} not subset of S_{b}"
    assert set(S[60]).issubset(set(S["full"]))
    print("nested sets:", {k: len(v) for k, v in S.items()}, flush=True)

    van16 = load_van(REF_WEEK)      # held for the whole run (85MB emb)
    lab16, emb16, pred16 = van16["lab"], van16["emb"], van16["pred"]

    levels = [0, 5, 15, 30, 60, "full"]
    kdirs = {}
    keep16 = {}                     # per-k reference mask (never-drift apps)
    for k in levels:
        kd = os.path.join(ROOT, f"results/inference/synth_sparse_k{k}")
        os.makedirs(kd, exist_ok=True)
        kdirs[k] = kd
        Sset = set(int(c) for c in S[k])
        keep16[k] = ~np.isin(lab16, list(Sset)) if Sset else np.ones(len(lab16), bool)
        # source week 16 = identity for every level
        write_week(kd, REF_WEEK, emb16, lab16, pred16)

    # stream forward weeks: load each ONCE, distribute to all k dirs (low memory)
    n17 = {}
    for w in FWD:
        v = load_van(w)
        for k in levels:
            Sset = set(int(c) for c in S[k])
            take = np.isin(v["lab"], list(Sset)) if Sset else np.zeros(len(v["lab"]), bool)
            km = keep16[k]
            emb = np.concatenate([emb16[km], v["emb"][take]])
            lab = np.concatenate([lab16[km], v["lab"][take]])
            pred = np.concatenate([pred16[km], v["pred"][take]])
            write_week(kdirs[k], w, emb, lab, pred)
            if w == 17:
                n17[k] = len(lab)
        del v
        print(f"  week {w} written to all {len(levels)} levels", flush=True)

    summary = {}
    for k in levels:
        nf = write_flags_meta(k, kdirs[k], S[k], flags_v5)
        summary[str(k)] = {"S_k_size": len(S[k]), "flagged_appweeks": nf, "dir": kdirs[k]}
        print(f"k={k}: |S_k|={len(S[k])}  flagged-appweeks={nf}  N(wk17)={n17[k]}  -> {kdirs[k]}", flush=True)

    json.dump({"draw_seed": DRAW_SEED, "degraded_n": int(len(deg)),
               "S": {str(k): [int(c) for c in v] for k, v in S.items()},
               "summary": summary}, open(os.path.join(ROOT, "results/inference/synth_sparse_meta.json"), "w"), indent=2)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
