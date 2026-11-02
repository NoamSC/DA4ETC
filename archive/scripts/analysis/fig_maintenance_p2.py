#!/usr/bin/env python
"""Canonical maintenance comparison on ONE protocol (P2):
macro-F1 over all 180 applications (absent -> 0), on the shared 10%
embedding subsample of each week, purchased flows excluded for the methods
that buy labels (their own holdout convention).

Fixes the metric mix of fig_maintenance_strategies.py, where MEDIC's curve
(all-180 subsample, from the detv5 log) was plotted against present-mask
full-sample curves for every other method (see
results/critics/owad_baseline_critique.md).

Outputs: figs/repair/fig_maintenance_p2.{png,pdf}
         figs/repair/maintenance_p2_metrics.json
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os as _os
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
# Env-overridable so new-backbone builds use the repro vanilla + oracle dirs.
_VAN_DIR = _os.environ.get('VAN_DIR', 'results/inference_auditfix/week_16_vanilla_bs64')
_RT_DIR = _os.environ.get('RETRAIN_DIR', 'results/inference/weekly_retrain_diagonal')
_RT_FWD = _os.environ.get('RETRAIN_FWD_DIR', 'results/inference/retrain_w42_fwd')
VAN = ROOT / _VAN_DIR
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]
RETRAIN_WK = 42


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def sub_info(w):
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    return v['true_labels'], v['embedding_indices']


def curve_dir(dirname, holdout_key=None):
    """P2 per week on the embedding subsample. Requires row alignment with the
    vanilla npz (verified via true_labels); falls back to own-file eval when the
    file carries its own labels of the same subsample length."""
    out, notes = {}, []
    for w in WEEKS:
        p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        t_v, sub = sub_info(w)
        t, pr = d['true_labels'], d['pred_labels']
        keep = None
        if holdout_key and holdout_key in d.files:
            keep = ~d[holdout_key].astype(bool)
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
            if keep is not None:
                keep = keep[sub] if len(keep) == len(t_v) else keep
                t, pr = t[keep], pr[keep]
        elif len(t) == len(sub):                     # already subsample-sized
            if not np.array_equal(t, t_v[sub]):
                notes.append(f'wk{w}: subsample labels differ, used own rows')
            if keep is not None:
                t, pr = t[keep], pr[keep]
        else:
            notes.append(f'wk{w}: rows unaligned (n={len(t)}), full-file P2')
        out[w] = p2(t, pr)
    return out, notes


def curve_log(pat):
    fs = sorted(glob.glob(str(ROOT / pat)))
    A = {}
    for line in open(fs[-1]):
        m = re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)', line)
        if m:
            A[int(m.group(1))] = float(m.group(3))
    return A


def sixmonth(froz, diag):
    fwd, _ = curve_dir(_RT_FWD)
    return {w: (froz[w] if w < RETRAIN_WK else
                diag.get(w, np.nan) if w == RETRAIN_WK else
                fwd.get(w, np.nan)) for w in WEEKS}


def main():
    allnotes = {}
    froz, allnotes['untouched'] = curve_dir(_VAN_DIR)
    rt, allnotes['retrain'] = curve_dir(_RT_DIR)
    dann, allnotes['dann'] = curve_dir('results/inference/dann_fwd_w16_diagonal')
    cotta, allnotes['cotta'] = curve_dir('results/inference_auditfix/week_16_cotta_bs256')
    rt26 = sixmonth(froz, rt)
    medic = curve_log('logs/*discdetv5_637345*.out')
    curves = {'Retrain weekly': rt, 'Retrain every 6 months': rt26, 'DANN': dann,
              'CoTTA': cotta, 'Untouched model': froz, 'MEDIC (ours)': medic}
    # Flat weekly labeling = 900 random labels/week through the same bank
    # refit as MEDIC (cell D of results/critics/schedule_machinery_bridge.md).
    # The earlier 'OWAD (adapted)' baseline was dropped (author decision,
    # 2026-07-13): its port degenerated to this flat policy.
    optional = [('Flat weekly labeling', 'results/inference/baseline_flat_bankrefit_w16_sel42', 'labeled_mask'),
                ('Self-training', 'results/inference/baseline_netttt_st_w16', None),
                ('DroidEvolver++', 'results/inference/baseline_droidevolver_w16', None),
                ('UniAlign', 'results/inference/baseline_unialign_w16', None)]
    for name, dirname, hk in optional:
        if len(list((ROOT / dirname).glob('WEEK-2022-*.npz'))) >= 30:
            curves[name], allnotes[name] = curve_dir(dirname, hk)

    style = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
             'Retrain every 6 months': dict(ls='--', color='#b57edc', lw=1.4),
             'DANN': dict(ls='-', color='#2980b9', lw=1.4),
             'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
             'Self-training': dict(ls='-', color='#7f8c8d', lw=1.3),
             'UniAlign': dict(ls='-', color='#d4ac0d', lw=1.3),
             'DroidEvolver++': dict(ls='-', color='#a04000', lw=1.3),
             'Flat weekly labeling': dict(ls='-', color='#16a085', lw=1.6),
             'Untouched model': dict(ls='-', color='#c0392b', lw=1.8),
             'MEDIC (ours)': dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3)}
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for name, cur in curves.items():
        ws = sorted(w for w in cur if np.isfinite(cur[w]))
        if ws:
            ax.plot(ws, [cur[w] for w in ws], label=name, **style.get(name, {}))
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$ (180 applications)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower left', framealpha=0.9, ncol=2)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_maintenance_p2.{ext}',
                    dpi=200 if ext == 'png' else None)

    dep_fq = np.mean([froz[w] for w in FQ]); ret_fq = np.mean([rt[w] for w in FQ if w in rt])
    summary = {}
    for name, cur in curves.items():
        ws = [w for w in WEEKS if w in cur and np.isfinite(cur[w])]
        fqv = np.mean([cur[w] for w in ws if w >= 41]) if ws else np.nan
        summary[name] = {'whole': float(np.mean([cur[w] for w in ws])),
                         'final_quarter': float(fqv),
                         'gap_closed_fq': float((fqv - dep_fq) / (ret_fq - dep_fq)),
                         'weeks': len(ws)}
    json.dump({'per_week': {n: {str(w): c[w] for w in sorted(c)} for n, c in curves.items()},
               'summary': summary, 'notes': allnotes,
               'protocol': 'P2: all-180 macro-F1, embedding subsample, own purchases excluded'},
              open(ROOT / 'figs/repair/maintenance_p2_metrics.json', 'w'), indent=1)
    for n, s in summary.items():
        print(f"{n:24s} whole {s['whole']:.4f}  FQ {s['final_quarter']:.4f}  gap {100*s['gap_closed_fq']:5.1f}%  ({s['weeks']} wks)")
    for k, v in allnotes.items():
        if v:
            print('NOTE', k, v[:3])


if __name__ == '__main__':
    main()
