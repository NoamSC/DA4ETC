#!/usr/bin/env python
"""
E9-lite aggregation: 5-seed detection-robustness severity sweep
===============================================================

Aggregates the seed-suffixed outputs of labelshift_severity_sweep.py
(seeds 42-46, Week-1 reference, estimator-variant panel) into

  results/critics/e9_severity_5seed.json      per (severity, arm): AUROC
                                              mean/std/min/max over seeds
  figs/critics/e9_auroc_vs_severity_5seed.png mean +/- std bands

Also answers:
  (a) does the ours/RLLS-vs-naive crossover severity survive seed variance?
  (b) is the bbse_soft > rlls gap at 500-1000x larger than the seed std?
and reports the determinism check of the fresh seed-42 run against the
canonical figs/isolation/labelshift_sweep_results_estimators.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '.')

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
SEEDS = [42, 43, 44, 45, 46]
ARMS = ['ours', 'naive', 'bbse_soft', 'rlls', 'em', 'em_bcts']
SEED_JSON = (ROOT / 'figs/isolation' /
             'labelshift_sweep_results_estimators_seed{s}.json')
CANON_JSON = ROOT / 'figs/isolation/labelshift_sweep_results_estimators.json'
OUT_JSON = ROOT / 'results/critics/e9_severity_5seed.json'
OUT_FIG = ROOT / 'figs/critics/e9_auroc_vs_severity_5seed.png'


def main():
    runs = {}
    for s in SEEDS:
        p = Path(str(SEED_JSON).format(s=s))
        if not p.exists():
            raise SystemExit(f'MISSING {p}')
        runs[s] = json.load(open(p))
    canon = json.load(open(CANON_JSON))

    severities = runs[SEEDS[0]]['config']['severities']
    for s in SEEDS:
        assert runs[s]['config']['severities'] == severities, s
        assert runs[s]['config']['seed'] == s, s

    # determinism check: fresh seed-42 vs canonical June run
    det = {}
    for a in ARMS:
        diffs = [abs(runs[42]['results'][a]['severities'][str(v)]['auroc']
                     - canon['results'][a]['severities'][str(v)]['auroc'])
                 for v in severities]
        det[a] = float(np.max(diffs))
    det_max = max(det.values())
    print(f'seed-42 fresh vs canonical: max |dAUROC| per arm = '
          f'{ {a: round(v, 4) for a, v in det.items()} } (overall {det_max:.4f})')

    # aggregate
    agg = {a: {} for a in ARMS}
    for a in ARMS:
        for v in severities:
            aus = np.array([runs[s]['results'][a]['severities'][str(v)]['auroc']
                            for s in SEEDS])
            agg[a][str(v)] = dict(mean=float(aus.mean()),
                                  std=float(aus.std(ddof=1)),
                                  min=float(aus.min()), max=float(aus.max()),
                                  per_seed={str(s): float(x)
                                            for s, x in zip(SEEDS, aus)})

    # (a) crossover: smallest severity where corrected arms beat naive, per seed
    cross = {}
    for a in ('ours', 'rlls', 'bbse_soft'):
        per_seed = {}
        for s in SEEDS:
            cs = None
            for v in severities:
                au_a = runs[s]['results'][a]['severities'][str(v)]['auroc']
                au_n = runs[s]['results']['naive']['severities'][str(v)]['auroc']
                if au_a > au_n:
                    cs = v
                    break
            per_seed[str(s)] = cs
        cross[a] = per_seed
    print('crossover severity (first s where arm > naive), per seed:')
    for a, d in cross.items():
        print(f'  {a:9s}: {d}')

    # (b) bbse_soft - rlls gap at 500 / 1000
    gaps = {}
    for v in (500.0, 1000.0):
        g = np.array([runs[s]['results']['bbse_soft']['severities'][str(v)]['auroc']
                      - runs[s]['results']['rlls']['severities'][str(v)]['auroc']
                      for s in SEEDS])
        gaps[str(v)] = dict(mean=float(g.mean()), std=float(g.std(ddof=1)),
                            per_seed={str(s): float(x)
                                      for s, x in zip(SEEDS, g)},
                            mean_over_std=float(g.mean() / g.std(ddof=1))
                            if g.std(ddof=1) > 0 else float('inf'))
        print(f'bbse_soft - rlls @ {v:g}x: mean {g.mean():+.4f} '
              f'+/- {g.std(ddof=1):.4f}  (per-seed {np.round(g, 4).tolist()})')

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(dict(
            config=dict(seeds=SEEDS, severities=severities,
                        source_jsons=[str(SEED_JSON).format(s=s)
                                      for s in SEEDS],
                        canonical_json=str(CANON_JSON),
                        inference_dir=runs[SEEDS[0]]['config']['inference_dir'],
                        n_trials=runs[SEEDS[0]]['config']['n_trials'],
                        note='positives/ground truth reused bit-identically '
                             'across seeds (real weeks); seed varies only the '
                             'injected-shift draws (negatives) and estimator '
                             'fitting'),
            determinism_check_seed42=dict(
                max_abs_dauroc_per_arm=det, max_abs_dauroc=det_max),
            aggregate=agg,
            crossover_vs_naive=cross,
            bbse_minus_rlls_gap=gaps), f, indent=2)
    print(f'Saved -> {OUT_JSON}')

    # figure
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.25,
                         'axes.spines.top': False, 'axes.spines.right': False})
    COL = dict(ours='#2c7bb6', naive='#e07b39', bbse_soft='#74add1',
               rlls='#41ab5d', em='#d73027', em_bcts='#a50026')
    LAB = dict(ours='Ours (BBSE-pinv residual)', naive='Naive (uncorrected)',
               bbse_soft='BBSE (soft confusion)', rlls='RLLS',
               em='SLD-EM / MLLS', em_bcts='MLLS + BCTS')
    MRK = dict(ours='o', naive='s', bbse_soft='D', rlls='v', em='P', em_bcts='X')
    xs = np.array(severities)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for a in ARMS:
        mu = np.array([agg[a][str(v)]['mean'] for v in severities])
        sd = np.array([agg[a][str(v)]['std'] for v in severities])
        main_arm = a in ('ours', 'rlls', 'bbse_soft', 'naive')
        ax.plot(xs, mu, color=COL[a], marker=MRK[a], ms=4.5,
                lw=2.0 if main_arm else 1.2,
                alpha=1.0 if main_arm else 0.55,
                ls='-' if main_arm else '--', label=LAB[a])
        if main_arm:
            ax.fill_between(xs, mu - sd, mu + sd, color=COL[a], alpha=0.18, lw=0)
    ax.axhline(0.5, color='#999', ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(['1\n(uniform)', '10', '100', '1000'])
    ax.set_xlabel('Injected label-shift severity $s$ '
                  '(weights $\\sim$ LogUniform$[1/s, s]$)')
    ax.set_ylabel('Detection AUROC (mean $\\pm$ std over 5 seeds)')
    ax.set_title('E9: seed robustness of detection AUROC vs label-shift '
                 'severity\n(Week-1 reference; seeds 42-46; bands = $\\pm$1 std)',
                 fontweight='bold', fontsize=10)
    ax.legend(fontsize=8, loc='lower left', ncol=2)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {OUT_FIG}')


if __name__ == '__main__':
    main()
