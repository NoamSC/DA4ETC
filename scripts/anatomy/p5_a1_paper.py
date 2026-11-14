#!/usr/bin/env python
"""IMC27 STEP 2.5: A1 for the paper - TLS refreshed with the completed Proteus run, and QUIC (AdaBN, TENT).

TLS: runs scripts/anatomy/a1_adaptation_damage.py unchanged (imported), with its output and count cache
redirected to results/anatomy/paper/ so the existing A1 files are not overwritten; the Proteus label names
the weeks it has (week 17 diverged twice, a reported failure).
QUIC: same per-app grouping and aggregation (a1.groups_from_fits / method_deltas / aggregate, NCLS = 50),
static = frozen 2024-W41 model on all test rows of the 50 apps (b1_anatomy panel), methods = b5_tta_quic.py
outputs on the same rows; groups from the static fits (THR 0.15); year = 30 forward weeks, FQ = last 12 used.

Step rule (user, 2026-11-03): jumped apps = steps that lose >= anat_common.GATE F1 at the step (gate_steps); a degraded app
with a smaller BIC step falls in the non-step ('ramp') group, as in p1. Never-changed apps are unaffected.

Output: results/anatomy/paper/a1_tls_v2.{json,md}, results/anatomy/paper/p5_a1_quic.json,
figs/anatomy/paper/tab_a1.{md,tex}. Run (CPU): python scripts/anatomy/p5_a1_paper.py [--skip_tls]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anat_common  # noqa: E402
from anat_common import ROOT, fit_all, gate_steps, jdump  # noqa: E402
import a1_adaptation_damage as A  # noqa: E402

_groups = A.groups_from_fits
A.groups_from_fits = lambda fits, thr: _groups(gate_steps(fits), thr)   # paper step rule for TLS (A.main) and QUIC
import b1_anatomy as B  # noqa: E402

P = f'{ROOT}/results/anatomy/paper'
QUIC_METHODS = [('AdaBN (bs256)', 'infer_tta_bnstats_bs256'), ('TENT (bs64)', 'infer_tta_tent_bs64'),
                ('DANN (label-free, fine-tuned per week; b6_dann_quic.py via b7)', 'infer_dann'),     # all forward weeks
                ('control: same fine-tune, no adversarial loss (lambda 0)', 'infer_dann_l0'),
                ('control: the same 10 epochs on source rows only', 'infer_dann_notarget')]
# static = the converged source (quic_data.SRC_RUN = the old 'source rows only' control), so DANN is compared with the same
# 10 extra epochs without the adversarial loss on target rows (13 Nov; before: vs_trained_longer)


def tls():
    anat_common.CACHE_DIR = f'{P}/cache'
    A.OUT = f'{P}/a1_tls_v2'
    d = 'results/inference_repro/proteus_w16'     # relative: week_npz prepends ROOT
    n = sum(os.path.exists(anat_common.week_npz(d, w)) for w in A.FWD)
    ms = A.BACKBONES['MM-w16']['methods']
    for i, (name, dd, rows) in enumerate(ms):
        if dd.endswith('proteus_w16'):
            ms[i] = (f'Proteus ({n}/36 wk; wk 17 diverged)', dd, rows)
    A.main()


def quic():
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    idx = {w: i for i, w in enumerate(weeks)}
    src = '2024-W41'
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    W = np.arange(len(fwd))                      # week ordinal within the forward weeks
    F1 = np.stack([B.f1(C[idx[w]]) for w in fwd])
    N = np.stack([C[idx[w]][3] for w in fwd])
    fits = fit_all(np.array([idx[w] for w in fwd], float), F1, N, ref)
    # a1 groups compare the calendar index of the week to the step week: keep the panel index as the week key
    scnt = {idx[w]: C[idx[w]] for w in fwd}
    A.NCLS = len(classes)
    g = A.groups_from_fits(fits, A.THR_MAIN)
    year, fq = {idx[w] for w in fwd}, {idx[w] for w in fwd[-12:]}
    rng = np.random.default_rng(0)
    rep = dict(source=src, forward_weeks=fwd, fq_weeks=fwd[-12:], n_groups={k: sum(v[0] == k for v in g.values())
                                                                               for k in ('stable', 'jump', 'ramp')},
               n_sparse=len(classes) - len(g), methods={})
    for name, sub in QUIC_METHODS:
        d = f'{ROOT}/results/anatomy/quic/{sub}'
        mcnt = {}
        for w in fwd:
            f = f'{d}/{w}.npz'
            if os.path.exists(f):
                z = np.load(f)
                mcnt[idx[w]] = B.counts(z['pred'].astype(int), z['true'].astype(int), len(classes))
        if not mcnt:
            continue
        deltas = A.method_deltas(scnt, mcnt, sorted(scnt))
        rep['methods'][name] = dict(dir=d, n_weeks=len(deltas), missing=[w for w in fwd if idx[w] not in mcnt],
                                    year=A.aggregate(deltas, g, year, rng), fq=A.aggregate(deltas, g, fq, rng))
        print(name, len(deltas), 'weeks', {k: round(rep['methods'][name]['fq'].get(k, {}).get('mean_dF1', np.nan), 3)
                                           for k in ('stable', 'jump_pre', 'jump_post', 'ramp')}, flush=True)
    jdump(rep, f'{P}/p5_a1_quic.json')
    return rep


def table(tls_rep, quic_rep):
    def cells(m):
        s, jp = m['fq'].get('stable', {}), m['fq'].get('jump_post', {})
        ci = s.get('ci95', [np.nan, np.nan])
        return [f"{m['fq'].get('d_macroF1', np.nan):+.3f}", f"{s.get('mean_dF1', np.nan):+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}]",
                f"{s.get('frac_harmed', np.nan):.2f} / {s.get('frac_helped', np.nan):.2f}",
                f"{jp.get('mean_dF1', np.nan):+.3f}" if jp else '–',
                f"{s.get('neg_mass_share', np.nan):.2f}" if s.get('neg_mass_share') is not None else '–']
    head = ['dataset / backbone', 'method', 'Δ macro-F1 (FQ)', 'never-changed apps: mean ΔF1 [95% CI]',
            'never-changed app-weeks harmed / helped (|ΔF1| > 0.05)', 'jumped apps after the jump: mean ΔF1',
            'share of all F1 losses on never-changed apps']
    rows = []
    for bb in ('MM-w16', 'FS-w16'):
        for name, m in (tls_rep or {}).get(bb, {}).get('methods', {}).items():
            if 'REF ONLY' in name:
                continue
            rows.append([f'TLS / {bb.split("-")[0]}', name] + cells(m))
    for name, m in (quic_rep or {}).get('methods', {}).items():
        rows.append(['QUIC / MM', name] + cells(m))
    md = ['# A1: unsupervised adaptation vs apps that never changed (auto-generated by scripts/anatomy/p5_a1_paper.py)', '',
          'FQ = final-quarter weeks (TLS 41-52; QUIC last 12 used weeks). Never changed = eligible app with drop <= 0.15 under the',
          'static model. ΔF1 = method minus static, same rows, per app-week (Ntrue >= 30). DANN = label-free (last epoch) only.', '',
          '| ' + ' | '.join(head) + ' |', '|---' * len(head) + '|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]
    open(f'{ROOT}/figs/anatomy/paper/tab_a1.md', 'w').write('\n'.join(md) + '\n')
    tex = ['% auto-generated by scripts/anatomy/p5_a1_paper.py', '\\begin{tabular}{llrrrrr}', '\\toprule',
           ' & '.join(['data', 'method', '$\\Delta$F1 FQ', 'never changed', 'harmed / helped', 'after jump', 'loss share']) + ' \\\\',
           '\\midrule'] + [' & '.join(r).replace('%', '\\%') + ' \\\\' for r in rows] + ['\\bottomrule', '\\end{tabular}']
    open(f'{ROOT}/figs/anatomy/paper/tab_a1.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip_tls', action='store_true')
    a = ap.parse_args()
    os.makedirs(P, exist_ok=True)
    if not a.skip_tls:
        tls()
    tr = json.load(open(f'{P}/a1_tls_v2.json')) if os.path.exists(f'{P}/a1_tls_v2.json') else None
    qr = quic()
    table(tr, qr)


if __name__ == '__main__':
    main()
