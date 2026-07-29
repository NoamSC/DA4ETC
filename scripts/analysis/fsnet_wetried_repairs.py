#!/usr/bin/env python
"""FS-Net "we tried" repair rows for tab:maint (prototype few-shot + open-set trigger).

Two NEGATIVE-CONTROL rows on the FS-Net backbone, mirroring the multimodal
prototype_fewshot_maintenance.py / openset_triggered_maintenance.py, but built ON
TOP of the SELF-CONTAINED FS-Net MEDIC loop (fsnet_medic_maintenance.py) so every
protocol constant, the detector, the accumulating paid bank, the eval mask and the
anchors are bit-identical to the FS-Net MEDIC-narrow row already in the table.
The ONLY thing each arm changes vs FS-Net MEDIC-narrow is one component:

  prototype_narrow : SAME BBSE detector (r_corr>tau), SAME narrow K=10 accumulating
                     paid bank, but the repair head is a plain NEAREST-CLASS-MEAN
                     (NCM / prototype) classifier instead of the cold balanced LR +
                     label-prior head.  Isolates the REPAIR HEAD (NCM vs LR).
  openset_narrow   : SAME NCM head + SAME K=10 buy rule, but the TRIGGER is an
                     off-the-shelf open-set score (region-mean MSP residual,
                     scheirer2013openset family) calibrated to fire the SAME number
                     of buyable (class,week) flags as the BBSE detector, so the label
                     budget is held fixed.  Isolates the TRIGGER (OSR vs BBSE).

MSP (max-softmax-probability) open-set score: FS-Net inference stores softmax, not
logits, so we use 1-max(softmax) per flow as the open-set/novelty score (Hendrycks
baseline; the recoverable MaxLogit surrogate). Region residual = current-week region
mean MSP minus the source-week region mean MSP.

P2 protocol: all-180 macro-F1 on the 10% embedding subsample, forward weeks 17-52
(FQ=41-52), seeds {1,2} averaged, gap-closed vs FS-Net's OWN static (0.534) /
weekly-retrain oracle (0.816) FQ anchors. Per-week resample bootstrap std
(B=1000), identical to fsnet_table3_assemble.py.

CPU-only (operates on cached FS-Net embeddings + softmax). Run via SLURM cpu-killable.

OUT: results/critics_repro/fsnet_wetried_repairs.json
"""
import os
import sys
import json
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# Reuse the FS-Net MEDIC machinery VERBATIM (same detector, banks, constants).
import fsnet_medic_maintenance as fm            # noqa: E402
from tau_null import bootstrap_tau_null         # noqa: E402

NUM_CLASSES = fm.NUM_CLASSES
REF_WEEK = fm.REF_WEEK
N_MIN_REGION = fm.N_MIN_REGION
HEAD_CAP = fm.HEAD_CAP
# KVAL overridable via WETRIED_K so the we-tried rows can be budget-matched to
# MEDIC-narrow (K=10, ~22k labels) or MEDIC-wide (K=24 -> ~53k labels). The buy
# rule kc=min(KVAL,max(5,len-10)) makes total labels scale ~linearly with K until
# per-week availability caps it.
KVAL = int(os.environ.get('WETRIED_K', fm.KVAL))
MIN_CURRENT = fm.MIN_CURRENT
FQ_START = fm.FQ_START
SEEDS = fm.SEEDS
OUT_TAG = os.environ.get('WETRIED_TAG', '')   # e.g. '_wide'; keeps json distinct

# FS-Net anchors (identical to fsnet_table3_baselines.py / _assemble.py).
STATIC_FQ, STATIC_WHOLE = 0.534, 0.645
ORACLE_FQ, ORACLE_WHOLE = 0.816, 0.845
GAP = ORACLE_FQ - STATIC_FQ


def msp_rows(soft):
    """Open-set novelty score per flow: 1 - max softmax (higher = more open)."""
    return 1.0 - soft.max(axis=1)


def region_msp(pred, soft):
    """Per-predicted-class region mean MSP (NaN where region below the gate)."""
    m = msp_rows(soft)
    out = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        sel = pred == c
        if sel.sum() >= N_MIN_REGION:
            out[c] = m[sel].mean()
    return out


def ncm_predict(bankX, bankY, X_eval):
    """Nearest-class-mean prototype head: one Euclidean centroid per class present
    in the bank; classify eval rows by nearest centroid. Plain prototype few-shot
    head (no covariance, no prior)."""
    classes = np.unique(bankY)
    cent = np.stack([bankX[bankY == c].mean(0) for c in classes])
    # squared euclidean; argmin over centroids
    d = (X_eval ** 2).sum(1)[:, None] - 2 * X_eval @ cent.T + (cent ** 2).sum(1)[None, :]
    return classes[d.argmin(1)]


def run_seed(weeks, ref, tau, seed, ref_msp):
    """One seed: returns per-week F1 curves for prototype_narrow + openset_narrow,
    plus per-arm label budgets. Two-pass so the OSR threshold can be calibrated to
    the BBSE flag count before the (bank-accumulating) buy replay."""
    rng = np.random.default_rng(seed)
    _, _, _, src_emb, src_lab = fm.load_week(REF_WEEK)
    bankX0, bankY0 = fm.source_bank(src_lab, src_emb, HEAD_CAP, rng)

    # ---- Pass A: per-week detector + OSR residual + buyable set ----
    per = {}
    n_bbse_flags = 0
    osr_candidates = []          # (residual, week, class) for all buyable regions
    for w in weeks:
        true, pred, soft, emb, lab = fm.load_week(w)
        z = np.load(Path(fm.INF_DIR) / f'WEEK-2022-{w:02d}.npz')
        eidx = z['embedding_indices']
        r = fm.r_corr_scores(pred, soft, ref)
        rmsp = region_msp(pred, soft)
        buyable = {c for c in range(NUM_CLASSES)
                   if (lab == c).sum() >= MIN_CURRENT}
        bbse = {c for c in buyable if np.isfinite(r[c]) and r[c] > tau}
        n_bbse_flags += len(bbse)
        for c in buyable:
            resid = rmsp[c] - ref_msp[c]
            if np.isfinite(resid):
                osr_candidates.append((resid, w, c))
        per[w] = dict(true=true, pred=pred, emb=emb, lab=lab, eidx=eidx,
                      buyable=buyable, bbse=bbse, rmsp=rmsp)

    # OSR threshold: top-n_bbse_flags residuals become the OSR flags (budget-matched).
    osr_flag_set = set()
    if n_bbse_flags > 0 and osr_candidates:
        osr_candidates.sort(key=lambda t: t[0], reverse=True)
        for resid, w, c in osr_candidates[:n_bbse_flags]:
            osr_flag_set.add((w, c))

    # ---- Pass B: replay, accumulate per-arm bank, NCM predict on held-out eval ----
    proto_bankX, proto_bankY = [], []
    os_bankX, os_bankY = [], []
    curves = {'prototype_narrow': {}, 'openset_narrow': {}}
    budgets = {'prototype_narrow': 0, 'openset_narrow': 0}

    for w in weeks:
        d = per[w]
        pred, emb, lab, eidx = d['pred'], d['emb'], d['lab'], d['eidx']

        def buy(flagset, bankX, bankY, arm, use_pair=False):
            held = np.zeros(len(emb), bool)
            for c in flagset:
                idx = np.where(lab == c)[0]
                if len(idx) >= MIN_CURRENT:
                    kc = min(KVAL, max(5, len(idx) - 10))
                    shots = rng.choice(idx, kc, replace=False)
                    bankX.append(emb[shots]); bankY.append(np.full(kc, c))
                    held[shots] = True
                    budgets[arm] += kc
            return held

        # prototype_narrow: BBSE flags
        held_p = buy(d['bbse'], proto_bankX, proto_bankY, 'prototype_narrow')
        # openset_narrow: OSR flags (budget-matched)
        os_flags = {c for c in d['buyable'] if (w, c) in osr_flag_set}
        held_o = buy(os_flags, os_bankX, os_bankY, 'openset_narrow')

        # eval per arm (subsample rows minus that arm's bought shots)
        for arm, held, bX, bY in (
                ('prototype_narrow', held_p, proto_bankX, proto_bankY),
                ('openset_narrow', held_o, os_bankX, os_bankY)):
            evalmask = ~held
            eme = emb[evalmask]; tve = lab[evalmask]
            if bX:
                X = np.concatenate([bankX0] + bX); Y = np.concatenate([bankY0] + bY)
            else:
                X, Y = bankX0, bankY0
            pr = ncm_predict(X, Y, eme)
            curves[arm][w] = fm.per_class_f1_all(tve, pr)

    return curves, budgets, n_bbse_flags, len(osr_flag_set)


def main():
    weeks = [w for w in range(17, 53)
             if (Path(fm.INF_DIR) / f'WEEK-2022-{w:02d}.npz').exists()]
    print(f"weeks: {weeks}")

    st, sp, ss, _, _ = fm.load_week(REF_WEEK)
    ref = fm.build_reference(st, sp, ss)
    ref_msp = region_msp(sp, ss)
    tau, tau_stats = bootstrap_tau_null(
        st, sp, ss, fm.build_reference, fm.r_corr_scores,
        tau_z=2.0, B=200, seed=0)
    print(f"tau={tau:.4f} (null mean={tau_stats['null_mean']:.4f} "
          f"std={tau_stats['null_std']:.4f})")

    arms = ['prototype_narrow', 'openset_narrow']
    seed_curves, seed_budgets = [], []
    for sd in SEEDS:
        c, b, nb, no = run_seed(weeks, ref, tau, sd, ref_msp)
        seed_curves.append(c); seed_budgets.append(b)
        print(f"  seed {sd}: BBSE flags {nb}  OSR flags {no}  budgets {b}")

    curve = {a: {} for a in arms}
    for w in weeks:
        for a in arms:
            curve[a][w] = float(np.mean([sc[a][w] for sc in seed_curves]))
    budgets = {a: float(np.mean([b[a] for b in seed_budgets])) for a in arms}

    rng = np.random.default_rng(0)
    FQw = [w for w in weeks if w >= FQ_START]
    rows = {}
    for a in arms:
        wv = np.array([curve[a][w] for w in weeks])
        fv = np.array([curve[a][w] for w in FQw])
        whole = float(wv.mean()); fq = float(fv.mean())
        whole_std = float(np.array([rng.choice(wv, len(wv), True).mean()
                                    for _ in range(1000)]).std())
        fq_std = float(np.array([rng.choice(fv, len(fv), True).mean()
                                 for _ in range(1000)]).std())
        gap_closed = (fq - STATIC_FQ) / GAP
        lab = int(round(budgets[a]))
        rows[a] = dict(labels=lab, labels_per_app=round(lab / NUM_CLASSES),
                       whole=whole, whole_std=whole_std, fq=fq, fq_std=fq_std,
                       gap_closed=float(gap_closed))
        print(f"\n{a}: labels {lab:,} ({rows[a]['labels_per_app']}/app)  "
              f"whole {whole:.3f}±{whole_std:.3f}  fq {fq:.3f}±{fq_std:.3f}  "
              f"gap {gap_closed*100:+.1f}%")

    out = dict(backbone='fsnet', tau=tau, n_apps=NUM_CLASSES,
               anchors=dict(static_fq=STATIC_FQ, oracle_fq=ORACLE_FQ, gap=GAP),
               seeds=SEEDS, weeks=weeks, rows=rows,
               curve={a: {str(w): curve[a][w] for w in weeks} for a in arms})
    outp = ROOT / f'results/critics_repro/fsnet_wetried_repairs{OUT_TAG}.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f"\nsaved {outp}")


if __name__ == '__main__':
    main()
