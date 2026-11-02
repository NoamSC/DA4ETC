#!/usr/bin/env python
"""
"Where it matters" quality metrics: do-nothing (frozen) vs ours (monitor+repair).
================================================================================

Catalogue-wide MEAN macro-F1 / accuracy structurally HIDE a surgical per-class
repair: most classes (and almost all flows) sit in healthy head classes that the
loop never touches, so any per-class fix is diluted by ~170 unchanged classes.
This script reports the metrics that isolate where the method actually operates:

  (a) Mean F1 on DEGRADED class-weeks   -- the cells the repair targets
      (drop = f1_ref - f1_true > DELTA_DEG, present class-weeks).
  (b) Year-end macro-F1 (last 12 fwd wk) -- after a year of accrued drift, the
      regime where a frozen model is weakest.
  (c) Classes kept usable (per-week count with F1 >= 0.5) -- catalogue health.
  (ref) catalogue-mean macro-F1 over the whole forward year (the diluted view).

"ours" is the deployed hybrid: the frozen softmax head for healthy classes, and
the MEASURED post-repair F1 (all-flagged joint repair) for every flagged
(R_corr>thr) AND degraded class-week. Same panel as tab:labelcost. Run for both
source regimes (Week-1 degraded / Week-16 clean).

    python scripts/analysis/where_it_matters.py
Outputs results/where_it_matters/metrics.json + a printed table.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
DELTA_DEG = 0.15
N_MIN = 30
KEEP_F1 = 0.5
YEAR_END_WK = 12
LABEL_MAP = '/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'

REGIMES = {
    'week1': dict(label='Week-1 (degraded; fwd year spans the Week-10 sensor shift)',
                  cache='figs/isolation/isolation_scores_cache.npz',
                  repair='results/repair/joint_repair_allflagged_w1_v01/metrics.json',
                  thr=0.3536258632788629, ref=1),
    'week16': dict(label='Week-16 (clean; post-artifact healthy peak)',
                   cache='figs/isolation_w16/isolation_scores_cache.npz',
                   repair='results/repair/joint_repair_allflagged_v01/metrics.json',
                   thr=0.21595234348064105, ref=16),
}


def _repaired_f1(path, name2idx):
    """{(class_idx, week): post-repair NCM F1} for flagged, non-false-alarm classes."""
    H = json.load(open(path)).get('repaired_class_history', {})
    out = {}
    for nm, entries in H.items():
        idx = name2idx.get(nm)
        if idx is None:
            continue
        for e in entries:
            if e.get('is_false_alarm'):
                continue
            f = e['after_ncm_f1']
            out[(idx, int(e['week']))] = f['mean'] if isinstance(f, dict) else f
    return out


def analyze(cache, repair, thr, ref, name2idx):
    z = np.load(cache, allow_pickle=True)
    wn = z['week_nums']; fwd = wn > ref; wnf = wn[fwd]
    F1t = z['F1_true'][fwd]; Nt = z['Ntrue'][fwd]; f1ref = z['f1_ref']; Rc = z['R_corr'][fwd]
    present = (Nt >= N_MIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t
    deg = present & np.isfinite(drop) & (drop > DELTA_DEG)
    nf = len(wnf)

    rep = _repaired_f1(repair, name2idx)
    Fo = F1t.copy()
    for t, w in enumerate(wnf):
        for c in range(F1t.shape[1]):
            if present[t, c] and deg[t, c] and Rc[t, c] > thr and (c, int(w)) in rep:
                Fo[t, c] = max(Fo[t, c], rep[(c, int(w))])

    def wk_macro(F, sl=slice(None)):
        v = [np.nanmean(F[t][present[t]]) for t in range(nf)[sl] if present[t].sum() > 0]
        return float(np.mean(v))

    def kept(F):
        return float(np.mean([(F[t][present[t]] >= KEEP_F1).sum()
                              for t in range(nf) if present[t].sum() > 0]))

    last = slice(nf - YEAR_END_WK, nf)
    return dict(
        n_forward_weeks=nf, n_degraded_classweeks=int(deg.sum()),
        present_classes_per_week=round(float(present.sum() / nf), 1),
        degraded_f1={'frozen': round(float(np.nanmean(F1t[deg])), 3),
                     'ours': round(float(np.nanmean(Fo[deg])), 3)},
        year_end_macro_f1={'frozen': round(wk_macro(F1t, last), 3),
                           'ours': round(wk_macro(Fo, last), 3)},
        classes_kept_ge_0p5={'frozen': round(kept(F1t), 1), 'ours': round(kept(Fo), 1)},
        catalogue_mean_f1={'frozen': round(wk_macro(F1t), 3), 'ours': round(wk_macro(Fo), 3)},
    )


def main():
    name2idx = json.load(open(LABEL_MAP))
    out = {}
    for key, cfg in REGIMES.items():
        out[key] = dict(label=cfg['label'],
                        **analyze(cfg['cache'], cfg['repair'], cfg['thr'], cfg['ref'], name2idx))
    Path('results/where_it_matters').mkdir(parents=True, exist_ok=True)
    json.dump(out, open('results/where_it_matters/metrics.json', 'w'), indent=2)

    rows = [('Mean F1 on degraded class-weeks', 'degraded_f1'),
            ('Year-end macro-F1 (last 12 wk)', 'year_end_macro_f1'),
            ('Classes kept usable (F1>=0.5)/wk', 'classes_kept_ge_0p5'),
            ('catalogue-mean macro-F1 (diluted)', 'catalogue_mean_f1')]
    for key, cfg in REGIMES.items():
        d = out[key]
        print(f"\n=== {cfg['label']} | {d['n_forward_weeks']} fwd wk, "
              f"{d['n_degraded_classweeks']} degraded class-weeks ===")
        print(f"{'metric':36s}{'do-nothing':>12s}{'ours':>10s}{'delta':>9s}")
        for name, k in rows:
            fr, ou = d[k]['frozen'], d[k]['ours']
            print(f"{name:36s}{fr:>12.3f}{ou:>10.3f}{ou-fr:>+9.3f}")


if __name__ == '__main__':
    main()
