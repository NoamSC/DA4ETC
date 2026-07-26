#!/usr/bin/env python
"""Aggregate EXPERIMENT A (seed variance) and EXPERIMENT B (label-free tau)
per-run JSONs into the two deliverable summary JSONs.

  A: results/critics/medic_fullrlls_maintenance_w16_seed{S}.json  (S in seeds)
     -> results/critics/medic_seedvar_w16.json
  B: results/critics/labelfree_tau_w16.json
     results/critics/medic_fullrlls_maintenance_w16_labelfree.json (tau run)
     results/critics/medic_fullrlls_maintenance_w16_seed42.json    (hindsight ref)
     -> results/critics/medic_labelfree_tau_w16.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
CR = ROOT / 'results/critics'
SEEDS = [42, 1, 2, 3, 4]
ANCHOR_MEDIC = 0.718


def fq(p, arm):
    d = json.load(open(p))
    return float(d['summary'][arm]['final_quarter'])


def aggregate_seedvar():
    runs = {s: CR / f'medic_fullrlls_maintenance_w16_seed{s}.json' for s in SEEDS}
    missing = [s for s, p in runs.items() if not p.exists()]
    if missing:
        print(f'[A] MISSING seed runs: {missing}', file=sys.stderr)
        return None
    per_seed = {}
    for s, p in runs.items():
        d = json.load(open(p))
        per_seed[s] = {a: float(d['summary'][a]['final_quarter'])
                       for a in ('medic', 'flat', 'deployed', 'retrain')}

    medic = np.array([per_seed[s]['medic'] for s in SEEDS])
    flat = np.array([per_seed[s]['flat'] for s in SEEDS])
    gap = flat - medic     # paired per-seed (flat - medic)

    # deployed/retrain are frozen-inference (seed-independent) -> constant
    dep = np.array([per_seed[s]['deployed'] for s in SEEDS])
    ret = np.array([per_seed[s]['retrain'] for s in SEEDS])

    gap_mean, gap_std = float(gap.mean()), float(gap.std(ddof=1))
    anchor_gap = 0.727 - 0.718   # 0.009
    verdict = ('gap 0.009 is WITHIN seed noise (|gap_mean| < 2*std): '
               'not distinguishable' if abs(gap_mean) < 2 * gap_std else
               'gap is > 2*std of the per-seed paired gap: distinguishable '
               'from seed noise')

    out = dict(
        experiment='A_seed_variance',
        regime='w16', seeds=SEEDS,
        per_seed={str(s): per_seed[s] for s in SEEDS},
        medic_fq=dict(mean=float(medic.mean()), std=float(medic.std(ddof=1)),
                      values=medic.tolist()),
        flat_fq=dict(mean=float(flat.mean()), std=float(flat.std(ddof=1)),
                     values=flat.tolist()),
        paired_gap_flat_minus_medic=dict(
            mean=gap_mean, std=gap_std, values=gap.tolist(),
            two_std=2 * gap_std, anchor_gap_0p009=anchor_gap),
        deployed_fq=dict(mean=float(dep.mean()), std=float(dep.std(ddof=1)),
                         seed_independent=bool(np.allclose(dep, dep[0]))),
        retrain_fq=dict(mean=float(ret.mean()), std=float(ret.std(ddof=1)),
                        seed_independent=bool(np.allclose(ret, ret[0]))),
        verdict=verdict)
    p = CR / 'medic_seedvar_w16.json'
    json.dump(out, open(p, 'w'), indent=2)
    print(f'[A] medic FQ {medic.mean():.4f}+-{medic.std(ddof=1):.4f}  '
          f'flat FQ {flat.mean():.4f}+-{flat.std(ddof=1):.4f}  '
          f'gap {gap_mean:+.4f}+-{gap_std:.4f} (2std={2*gap_std:.4f})')
    print(f'[A] {verdict}')
    print(f'[A] -> {p}')
    return out


def aggregate_labelfree():
    tau_p = CR / 'labelfree_tau_w16.json'
    hind_p = CR / 'medic_fullrlls_maintenance_w16_seed42.json'
    lf_p = CR / 'medic_fullrlls_maintenance_w16_labelfree.json'
    for p in (tau_p, hind_p, lf_p):
        if not p.exists():
            print(f'[B] MISSING {p}', file=sys.stderr)
            return None
    tau = json.load(open(tau_p))
    hind = json.load(open(hind_p))
    lf = json.load(open(lf_p))

    hind_thr = float(hind['thr_rlls'])
    lf_thr = float(lf['thr_rlls'])
    hind_flags = int(hind['n_flags_rlls'])
    lf_flags = int(lf['n_flags_rlls'])
    hind_fq = float(hind['summary']['medic']['final_quarter'])
    lf_fq = float(lf['summary']['medic']['final_quarter'])

    defused = abs(lf_fq - ANCHOR_MEDIC) <= 0.01
    verdict = (
        f'MEDIC-narrow FQ under LABEL-FREE tau = {lf_fq:.4f} vs hindsight '
        f'{hind_fq:.4f} (anchor 0.718); |delta vs anchor| = '
        f'{abs(lf_fq - ANCHOR_MEDIC):.4f}. '
        + ('Hindsight-calibration critique DEFUSED (label-free FQ within 0.01 '
           'of 0.718).' if defused else
           'Label-free FQ is NOT within 0.01 of 0.718 -- report the delta '
           'honestly.'))

    out = dict(
        experiment='B_labelfree_tau',
        regime='w16',
        statistic='R_rlls (RLLS-corrected entropy residual; the MEDIC-narrow '
                  'detection statistic)',
        labelfree_recipe='reference-week self-null mean + 2*std (source-side '
                         'only, no forward-week labels)',
        reference_week_null=tau['rlls_null'],
        bbse_null_for_reference=tau['bbse_null'],
        hindsight_thr=hind_thr,
        labelfree_thr=lf_thr,
        n_flags_hindsight=hind_flags,
        n_flags_labelfree=lf_flags,
        medic_fq_hindsight=hind_fq,
        medic_fq_labelfree=lf_fq,
        anchor_medic_fq=ANCHOR_MEDIC,
        delta_vs_anchor=float(lf_fq - ANCHOR_MEDIC),
        verdict=verdict)
    p = CR / 'medic_labelfree_tau_w16.json'
    json.dump(out, open(p, 'w'), indent=2)
    print(f'[B] hindsight thr={hind_thr:.5f} ({hind_flags} flags) FQ={hind_fq:.4f}')
    print(f'[B] labelfree thr={lf_thr:.5f} ({lf_flags} flags) FQ={lf_fq:.4f}')
    print(f'[B] {verdict}')
    print(f'[B] -> {p}')
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('a', 'both'):
        aggregate_seedvar()
    if which in ('b', 'both'):
        aggregate_labelfree()
