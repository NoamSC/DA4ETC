#!/usr/bin/env python
"""B1: step-vs-ramp anatomy on CESNET-QUICEXT-25 (frozen source 2024-W41, multimodal backbone).

Inputs: results/anatomy/quic/infer_<run>/<week>.npz (rowkey, pred over the 50 apps) and
labels /home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/<week>.parquet (ROWKEY, APP, SPLIT;
servicemap rules, 100% agreement with the official datazoo labels). Only flows of the 50
apps are scored (background classes excluded, as TLS-Year22 keeps only labelled apps).

Weeks: forward = after the source week, 2024-W42 .. 2025-W22. Excluded (user plan): 2024-W22,
2024-W23 (collection ramp-up), 2024-W44, 2024-W50, 2025-W11 (outages). x = running week index
(continuous across the year boundary). Flag: 27-28 Mar 2025 (2025-W13) candidate collection
change: changepoints within +-1 week are counted and the stats are recomputed without them.
Procedure: canonical e4 (anat_common.fit_all / anatomy_stats): present = Ntrue >= 30,
eligible >= 15 present forward weeks, drop = F1_ref - min F1, BIC step (k=3) vs ramp (k=2),
logistic 10-90% width; thresholds 0.10-0.25; app-bootstrap CI; permutation null.
Output: results/anatomy/b1_quic_anatomy.{json,md}, per-class panel cache results/anatomy/quic/panel_<run>.npz
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, fit_all, anatomy_stats, jdump  # noqa: E402
import quic_data as Q  # noqa: E402
from a3_anatomy_robustness import boot_ci, perm_null, step_week_hist, edge_classes  # noqa: E402

BASE = f'/home/anatbr/dataset/CESNET-QUICEXT-25'
EXCL = {'2024-W22', '2024-W23', '2024-W44', '2024-W50', '2025-W11'}
FLAG = '2025-W13'
THRS = [0.10, 0.15, 0.20, 0.25]


def counts(pred, true, C):
    tp = np.bincount(true[pred == true], minlength=C)[:C]
    npred = np.bincount(pred, minlength=C)[:C]
    nt = np.bincount(true, minlength=C)[:C]
    return np.stack([tp, npred - tp, nt - tp, nt])


def f1(c):
    tp, fp, fn, _ = c.astype(float)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def panel(run):
    cp = f'{ROOT}/results/anatomy/quic/panel_{run}.npz'
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=True)
        return list(z['weeks']), z['C'], list(z['classes'])
    d = f'{ROOT}/results/anatomy/quic/infer_{run}'
    weeks = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npz'))
    classes = None
    allc = []
    for w in weeks:
        z = np.load(f'{d}/{w}.npz')
        classes = list(z['classes'])
        c2i = {c: i for i, c in enumerate(classes)}
        lab = pd.read_parquet(f'{BASE}/labels_v2_bare1/{w}.parquet')
        lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']  # 2025-W22 has 74 dup keys, same APP
        app = pd.Series(z['rowkey']).map(lab)
        assert app.notna().all(), f'label join failed {w}'
        keep = app.isin(c2i).to_numpy()
        true = app[keep].map(c2i).to_numpy()
        allc.append(counts(z['pred'][keep].astype(int), true, len(classes)))
        print(w, int(keep.sum()), flush=True)
    C = np.stack(allc)
    np.savez(cp, weeks=np.array(weeks), C=C, classes=np.array(classes))
    return weeks, C, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=Q.SRC_RUN)
    a = ap.parse_args()
    src = a.run.split('_')[-1] if re.fullmatch(r'source_\d{4}-W\d{2}', a.run) else Q.SRC_WEEK
    weeks, C, classes = panel(a.run)
    idx = {w: i for i, w in enumerate(weeks)}
    f1_ref = f1(C[idx[src]])
    f1_ref = np.where(C[idx[src]][3] > 0, f1_ref, np.nan)
    fwd = [w for w in weeks if w > src and w not in EXCL]
    W = np.array([idx[w] for w in fwd], float)
    F1 = np.stack([f1(C[idx[w]]) for w in fwd])
    N = np.stack([C[idx[w]][3] for w in fwd])
    rng = np.random.default_rng(0)
    res = dict(run=a.run, source=src, classes=classes, forward_weeks=fwd, excluded=sorted(EXCL),
               macro_f1={w: float(f1(C[idx[w]]).mean()) for w in weeks})
    fits = fit_all(W, F1, N, f1_ref)
    res['sweep'] = [anatomy_stats(fits, t) for t in THRS]
    res['ci_thr015'] = boot_ci(fits, 0.15, rng)
    res['null_thr015'] = perm_null(W, F1, N, fits, 0.15, rng)
    h = step_week_hist(fits, 0.15)
    res['step_week_hist_thr015'] = {weeks[int(k)]: v for k, v in h.items()}
    first, last = edge_classes(W, F1, N, fits)
    deg = {c for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    res['edge'] = dict(first=len(deg & first), last=len(deg & last),
                       without=anatomy_stats({c: r for c, r in fits.items() if c not in ((first | last) & deg)}, 0.15))
    fi = idx[FLAG]
    flag_cls = {c for c in deg if abs(fits[c]['step_week'] - fi) <= 1}
    res['flag_mar2025'] = dict(n_steps_within_1wk=len(flag_cls), apps=sorted(classes[c] for c in flag_cls),
                               without=anatomy_stats({c: r for c, r in fits.items() if c not in flag_cls}, 0.15))
    res['fits'] = {classes[c]: dict(r, step_week_label=weeks[int(r['step_week'])]) for c, r in fits.items()}
    jdump(res, f'{ROOT}/results/anatomy/b1_quic_anatomy.json')
    s = [x for x in res['sweep'] if x['threshold'] == 0.15][0]
    ci = res['ci_thr015']
    fq = fwd[-12:]
    L = ['# QUICEXT-25 anatomy (frozen source 2024-W41; auto-generated)', '',
         f"Forward weeks used: {len(fwd)} ({fwd[0]} .. {fwd[-1]}); excluded {sorted(EXCL)}. "
         f"Macro-F1 (50 apps): source {res['macro_f1'][src]:.3f}; final 12 used weeks {np.mean([res['macro_f1'][w] for w in fq]):.3f}.", '',
         '| THR | eligible | degraded | step | step fraction | mass in steps | median width, step apps (wk) |', '|---|---|---|---|---|---|---|']
    for x in res['sweep']:
        L.append(f"| {x['threshold']} | {x['n_eligible']} | {x['n_degraded']} | {x.get('n_step', '-')} | "
                 f"{x.get('step_fraction', float('nan')):.3f} | {x.get('lost_mass_share_step', float('nan')):.3f} | "
                 f"{x.get('median_width_step') or float('nan'):.2f} |")
    L += ['', f"THR 0.15: step fraction CI {ci['step_fraction_ci95']}, mass CI {ci['mass_share_ci95']}; permutation null {res['null_thr015']['null_step_fraction_mean']:.2f}.",
          f"Boundary-clamped steps: first {res['edge']['first']}, last {res['edge']['last']}; without them: "
          f"{res['edge']['without'].get('step_fraction', float('nan')):.3f} / {res['edge']['without'].get('lost_mass_share_step', float('nan')):.3f}.",
          f"27-28 Mar 2025 flag ({FLAG} +-1 wk): {res['flag_mar2025']['n_steps_within_1wk']} step changepoints {res['flag_mar2025']['apps']}; without them "
          f"{res['flag_mar2025']['without'].get('step_fraction', float('nan')):.3f} / {res['flag_mar2025']['without'].get('lost_mass_share_step', float('nan')):.3f}.",
          f"Step-week histogram: {res['step_week_hist_thr015']}"]
    open(f'{ROOT}/results/anatomy/b1_quic_anatomy.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
