#!/usr/bin/env python
"""Compute FS-Net baseline rows for Table III (tab:maint).

P2 protocol (matches fsnet_medic_maintenance.py): all-180 macro-F1 on the 10%
embedded subsample (rows given by embedding_indices), true_labels vs pred_labels.
Whole-year = mean weeks 17-52; final-quarter = mean weeks 41-52. B=1000 eval
bootstrap (per-week resample) std on both. Gap-closed anchored on FS-Net's OWN
static/retrain-oracle FQ.
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]

STATIC_FQ, STATIC_WHOLE = 0.534, 0.645
ORACLE_FQ, ORACLE_WHOLE = 0.816, 0.845
GAP = ORACLE_FQ - STATIC_FQ

BASELINES = [
    ('Static model',            'fsnet_source16',          0),
    ('AdaBN',                   'fsnet_bnstats_w16',       0),
    ('TENT',                    'fsnet_tent_w16',          0),
    ('CoTTA',                   'fsnet_cotta_w16',         0),
    ('Self-training',           'fsnet_netttt_st_w16',     0),
    ('DroidEvolver++',          'fsnet_droidevolver_w16',  0),
    ('UniAlign',                'fsnet_unialign_w16',      0),
    ('DANN',                    'fsnet_dann_fwd_w16_diagonal', 0),
]


def src_eidx(w):
    """Per-week 10% embedding subsample indices from the FS-Net source dir."""
    z = np.load(ROOT / 'results/inference/fsnet_source16' / f'WEEK-2022-{w:02d}.npz')
    return z['embedding_indices'], z['true_labels']


def week_f1(dirname, w):
    p = ROOT / 'results/inference' / dirname / f'WEEK-2022-{w:02d}.npz'
    if not p.exists():
        return None
    z = np.load(p)
    t, pr = z['true_labels'], z['pred_labels']
    seidx, strue = src_eidx(w)
    if len(t) == len(strue) and np.array_equal(t, strue):
        # full-length arrays aligned to source: use per-week source eidx
        # (or the file's own eidx, which is identical for these dirs).
        eidx = z['embedding_indices'] if 'embedding_indices' in z.files else seidx
        ts, ps = t[eidx], pr[eidx]
    elif len(t) == len(seidx) and np.array_equal(t, strue[seidx]):
        # already the 10% subsample (droidevolver): score directly
        ts, ps = t, pr
    else:
        raise ValueError(f'{dirname} wk{w}: rows unaligned (n={len(t)})')
    return float(f1_score(ts, ps, labels=list(range(N)), average='macro', zero_division=0))


def summarize(dirname):
    per = {w: week_f1(dirname, w) for w in WEEKS}
    present = {w: v for w, v in per.items() if v is not None}
    if not present:
        return None
    whole_ws = [w for w in WEEKS if w in present]
    fq_ws = [w for w in FQ if w in present]
    whole = float(np.mean([present[w] for w in whole_ws]))
    fq = float(np.mean([present[w] for w in fq_ws])) if fq_ws else float('nan')
    # B=1000 eval bootstrap over per-week scores.
    rng = np.random.default_rng(0)
    wv = np.array([present[w] for w in whole_ws]); fv = np.array([present[w] for w in fq_ws])
    wb = np.array([np.mean(rng.choice(wv, len(wv), replace=True)) for _ in range(1000)])
    fb = np.array([np.mean(rng.choice(fv, len(fv), replace=True)) for _ in range(1000)]) if len(fv) else np.array([np.nan])
    return dict(per_week={str(w): present[w] for w in whole_ws},
                whole=whole, whole_std=float(wb.std()),
                fq=fq, fq_std=float(fb.std()),
                n_whole=len(whole_ws), n_fq=len(fq_ws),
                missing_whole=[w for w in WEEKS if w not in present],
                missing_fq=[w for w in FQ if w not in present],
                gap_closed=float((fq - STATIC_FQ) / GAP))


def main():
    results = {}
    pending = []
    for name, dirname, _labels in BASELINES:
        s = summarize(dirname)
        if s is None:
            pending.append((name, dirname, 0))
            results[name] = {'status': 'PENDING', 'dir': dirname, 'npz_count': 0}
            continue
        if s['n_whole'] < len(WEEKS):
            pending.append((name, dirname, s['n_whole']))
        results[name] = dict(status='OK' if s['n_whole'] == len(WEEKS) else 'PARTIAL',
                             dir=dirname, **s)
    json.dump({'anchors': dict(static_fq=STATIC_FQ, static_whole=STATIC_WHOLE,
                               oracle_fq=ORACLE_FQ, oracle_whole=ORACLE_WHOLE, gap=GAP),
               'results': results, 'pending': pending},
              open(ROOT / 'results/critics/fsnet_table3_rows_raw.json', 'w'), indent=2)

    print(f"{'Method':16s} {'st':7s} {'n':6s} {'Whole':16s} {'FQ':16s} {'gap%':6s}")
    for name, dirname, _ in BASELINES:
        r = results[name]
        if r['status'] == 'PENDING':
            print(f"{name:16s} PENDING (0 npz)")
            continue
        miss = f" miss{r['missing_fq']}" if r['missing_fq'] else ""
        print(f"{name:16s} {r['status']:7s} {r['n_whole']}/{len(WEEKS)}  "
              f"{r['whole']:.3f}+-{r['whole_std']:.3f}  {r['fq']:.3f}+-{r['fq_std']:.3f}  "
              f"{100*r['gap_closed']:+5.1f}%{miss}")


if __name__ == '__main__':
    main()
