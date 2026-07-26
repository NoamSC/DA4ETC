#!/usr/bin/env python
"""
SCORE LP-FT FS-Net vs the FS-Net MEDIC anchors (all-180 macro-F1, P2, FQ 41..52).
=================================================================================

Mirrors fsnet_medic_maintenance's scoring EXACTLY: p2 (all-180 macro-F1, absent
classes contribute 0) computed on the FS-Net inference's aligned 10% embedding
subsample (results/inference/fsnet_source16/<week>.npz embedding_indices). The
LP-FT arm infers the FULL week; we align to the FS-Net vanilla npz by row-identity
(true_labels match) then restrict to the subsample -- the SAME rows the MEDIC arms
scored on -- so LP-FT's FQ is directly comparable to
backbone_fsnet_maintenance_bootstrap.json (deployed 0.534 / narrow 0.664 /
wide 0.647 / oracle 0.817).

FORGETTING: stable-subset (never-flagged apps) macro-F1 vs deployed. The
never-flagged set is the FS-Net detector's own: apps never flagged by r_corr>tau in
ANY forward week (tau from the bootstrap null in the anchors json), reusing
fsnet_medic_maintenance's build_reference / r_corr_scores verbatim.

OUT: results/critics/ft_lpft_fsnet.json
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import argparse
import numpy as np

import fsnet_medic_maintenance as FM   # build_reference, r_corr_scores, load_week

VAN_DIR = _root / 'results/inference/fsnet_source16'
LPFT_DIR = _root / 'results/critics/lpft_fsnet'
ANCHORS = _root / 'results/critics/backbone_fsnet_maintenance_bootstrap.json'
N = FM.NUM_CLASSES
REF_WEEK = FM.REF_WEEK
FQ_START = FM.FQ_START


def p2(true, pred, n=N):
    f1 = np.zeros(n)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def macro_f1_subset(true, pred, classes):
    """macro-F1 restricted to a subset of class labels (mean over those classes,
    each F1 in the full-prediction space so poaching INTO these classes counts)."""
    if len(classes) == 0:
        return float('nan')
    f1s = []
    for c in classes:
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1s))


def van_sub(w):
    """(true_full, embedding_indices) for the FS-Net vanilla npz of week w."""
    v = np.load(VAN_DIR / f'WEEK-2022-{w:02d}.npz')
    return v['true_labels'], v['embedding_indices'], v['pred_labels']


def lpft_sub_pred(w):
    """LP-FT full-week (true,pred) aligned to the vanilla subsample -> (t_sub, p_sub).
    Row identity: LP-FT infers under the identical protocol (seed=42, frac=0.1) so
    its true_labels order == vanilla true_labels order; restrict to embedding_indices."""
    p = LPFT_DIR / f'WEEK-2022-{w:02d}.npz'
    if not p.exists():
        return None
    d = np.load(p)
    t, pr = d['true_labels'], d['pred_labels']
    t_v, sub, _ = van_sub(w)
    if len(t) == len(t_v) and np.array_equal(t, t_v):
        return t[sub], pr[sub]
    # fallback: same subsample length already
    if len(t) == len(sub):
        assert np.array_equal(t, t_v[sub]), f"wk{w}: subsample labels differ"
        return t, pr
    raise RuntimeError(f"wk{w}: LP-FT rows ({len(t)}) align neither to full "
                       f"({len(t_v)}) nor subsample ({len(sub)})")


def compute_flagged_set(weeks, tau):
    """Union of FS-Net-detector-flagged classes across forward weeks (r_corr>tau),
    using the SAME reference (W16) and r_corr recipe as fsnet_medic_maintenance."""
    st, sp, ss, _, _ = FM.load_week(REF_WEEK)
    ref = FM.build_reference(st, sp, ss)
    flagged = set()
    for w in weeks:
        _, pred, soft, _, _ = FM.load_week(w)
        r = FM.r_corr_scores(pred, soft, ref)
        for c in range(N):
            if np.isfinite(r[c]) and r[c] > tau:
                flagged.add(int(c))
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='41-52')
    ap.add_argument('--out', default='results/critics/ft_lpft_fsnet.json')
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.weeks.split('-'))
    weeks = [w for w in range(lo, hi + 1)
             if (LPFT_DIR / f'WEEK-2022-{w:02d}.npz').exists()]
    print(f"scoring LP-FT weeks: {weeks}")

    anchors = json.load(open(ANCHORS))
    tau = anchors['tau']
    A = anchors['fq']  # deployed / medic_narrow / medic_wide / retrain_oracle

    # ---- per-week LP-FT p2 on the vanilla subsample ----
    lpft_curve, dep_curve = {}, {}
    for w in weeks:
        r = lpft_sub_pred(w)
        if r is None:
            continue
        t_sub, p_sub = r
        lpft_curve[w] = p2(t_sub, p_sub)
        # deployed on the same subsample (FS-Net frozen argmax)
        t_v, sub, dep_pred = van_sub(w)
        dep_curve[w] = p2(t_v[sub], dep_pred[sub])

    fq_weeks = [w for w in weeks if w >= FQ_START]
    lpft_fq = float(np.mean([lpft_curve[w] for w in fq_weeks])) if fq_weeks else float('nan')
    dep_fq_recompute = float(np.mean([dep_curve[w] for w in fq_weeks])) if fq_weeks else float('nan')

    # ---- forgetting: stable-subset (never-flagged) macro-F1, LP-FT vs deployed ----
    # never-flagged set determined over the full FS-Net forward range (17..52), the
    # same range the FS-Net MEDIC detector ran over.
    all_fwd = [w for w in range(17, 53)
               if (VAN_DIR / f'WEEK-2022-{w:02d}.npz').exists()]
    flagged = compute_flagged_set(all_fwd, tau)
    present_fq = set()
    for w in fq_weeks:
        t_v, sub, _ = van_sub(w)
        present_fq |= set(np.unique(t_v[sub]).tolist())
    stable = sorted((present_fq - flagged))
    print(f"flagged apps (any week): {len(flagged)}; FQ-present: {len(present_fq)}; "
          f"stable (never-flagged & present in FQ): {len(stable)}")

    lpft_stable, dep_stable = [], []
    for w in fq_weeks:
        r = lpft_sub_pred(w)
        if r is None:
            continue
        t_sub, p_sub = r
        t_v, sub, dep_pred = van_sub(w)
        lpft_stable.append(macro_f1_subset(t_sub, p_sub, stable))
        dep_stable.append(macro_f1_subset(t_v[sub], dep_pred[sub], stable))
    lpft_stable_fq = float(np.nanmean(lpft_stable)) if lpft_stable else float('nan')
    dep_stable_fq = float(np.nanmean(dep_stable)) if dep_stable else float('nan')

    # ---- verdict ----
    beats_narrow = lpft_fq > A['medic_narrow']
    beats_wide = lpft_fq > A['medic_wide']
    forgets = lpft_stable_fq < dep_stable_fq - 0.005   # >0.5pt drop = forgetting

    out = dict(
        arm='lpft_fsnet', backbone='fsnet',
        weeks=weeks, fq_weeks=fq_weeks, fq_start=FQ_START,
        anchors=A, tau=tau,
        lpft_fq=lpft_fq,
        lpft_curve={str(w): lpft_curve[w] for w in weeks},
        deployed_fq_recomputed=dep_fq_recompute,
        stable_subset=dict(
            n_flagged_any=len(flagged), n_present_fq=len(present_fq),
            n_stable=len(stable),
            lpft_stable_fq=lpft_stable_fq, deployed_stable_fq=dep_stable_fq,
            forgetting_delta=lpft_stable_fq - dep_stable_fq),
        verdict=dict(
            beats_medic_narrow=bool(beats_narrow),
            beats_medic_wide=bool(beats_wide),
            forgets_stable_subset=bool(forgets),
            lpft_vs_narrow=lpft_fq - A['medic_narrow'],
            lpft_vs_wide=lpft_fq - A['medic_wide'],
            lpft_vs_deployed=lpft_fq - A['deployed'],
            lpft_vs_oracle=lpft_fq - A['retrain_oracle']),
    )
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print("\n=== LP-FT FS-Net final-quarter (weeks 41..52) all-180 macro-F1 ===")
    print(f"  LP-FT               {lpft_fq:.4f}")
    print(f"  MEDIC-narrow (anch) {A['medic_narrow']:.4f}  (LP-FT {'>' if beats_narrow else '<='} narrow, "
          f"d={lpft_fq-A['medic_narrow']:+.4f})")
    print(f"  MEDIC-wide   (anch) {A['medic_wide']:.4f}  (LP-FT {'>' if beats_wide else '<='} wide, "
          f"d={lpft_fq-A['medic_wide']:+.4f})")
    print(f"  deployed     (anch) {A['deployed']:.4f}  (recomputed {dep_fq_recompute:.4f})")
    print(f"  oracle       (anch) {A['retrain_oracle']:.4f}")
    print(f"  stable-subset macro-F1: LP-FT {lpft_stable_fq:.4f} vs deployed "
          f"{dep_stable_fq:.4f} (delta {lpft_stable_fq-dep_stable_fq:+.4f}, "
          f"forgets={forgets})")
    print(f"\nsaved {outp}")


if __name__ == '__main__':
    main()
