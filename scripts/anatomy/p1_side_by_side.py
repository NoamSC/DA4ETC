#!/usr/bin/env python
"""IMC27 STEP 2.1: TLS-Year22 vs QUICEXT-25 anatomy side by side (paper table).

Same canonical e4 procedure on both datasets (anat_common.fit_all / anatomy_stats; THR 0.15;
present = Ntrue >= 30): step fraction [app-bootstrap CI], share of lost F1 carried by step apps
[CI], median 10-90% transition width over STEP apps (and over all degraded apps), shuffled-week
control (each degraded app's week order permuted; NPERM permutations; p = share of permutations
with a step fraction >= the observed one), and how concentrated the jumps are in time.

Panels:
  TLS   = MM backbone, week-16 source, weeks 17-52 (figs_repro/isolation_scores_cache.npz; = A3 'MM-w16')
  QUIC  = MM backbone, source 2024-W41, 30 forward weeks (results/anatomy/quic/panel_source_2024-W41.npz; = b1_anatomy)
Variants: each dataset with and without its one big co-timed cluster (apps whose step changepoint
falls in it are removed from every count, as a4d does): TLS weeks 25-26 (22 June 2022), QUIC 2025-W08 (17 Feb 2025).

Output: results/anatomy/paper/p1_side_by_side.json, figs/anatomy/paper/tab_side_by_side.{md,tex}
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, N_PRESENT, fit_all, anatomy_stats, jdump, fit_step, fit_lin, bic  # noqa: E402
from a3_anatomy_robustness import from_cache, boot_ci  # noqa: E402
import b1_anatomy as B  # noqa: E402

THR = 0.15
NPERM = int(os.environ.get('NPERM', 1000))
OUTJ = f'{ROOT}/results/anatomy/paper/p1_side_by_side.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_side_by_side'


def perm_null(W, F1, N, fits, rng):
    present = (N >= N_PRESENT) & np.isfinite(F1)
    deg = [c for c, r in fits.items() if r['drop'] > THR]
    obs = np.mean([fits[c]['step_wins'] for c in deg])
    wins = np.empty(NPERM)
    for p in range(NPERM):
        k = 0
        for c in deg:
            m = present[:, c]
            x = W[m].astype(float)
            y = rng.permutation(F1[m, c])
            n = len(y)
            k += bic(fit_step(x, y)[0], n, 3) < bic(fit_lin(x, y), n, 2)
        wins[p] = k / len(deg)
    return dict(null_mean=float(wins.mean()), null_p95=float(np.percentile(wins, 95)),
                p_ge_observed=float((1 + (wins >= obs).sum()) / (1 + NPERM)), n_perm=NPERM)


def timing(fits, label):
    st = [r for r in fits.values() if r['drop'] > THR and r['step_wins']]
    wk = [label(r['step_week']) for r in st]
    u, n = np.unique(wk, return_counts=True)
    top = int(n.argmax())
    return dict(n_distinct_step_weeks=int(len(u)), top_week=str(u[top]), top_week_n=int(n[top]),
                top_week_share=float(n[top] / len(st)), step_week_hist={str(a): int(b) for a, b in zip(u, n)})


def variant(name, W, F1, N, fits_full, exclude, label, rng, note):
    fits = {c: r for c, r in fits_full.items() if c not in exclude}
    s = anatomy_stats(fits, THR)
    sweep = [anatomy_stats(fits, t) for t in (0.10, 0.15, 0.20, 0.25)]
    deg = [r for r in fits.values() if r['drop'] > THR]
    rec = dict(name=name, note=note, n_removed_cluster_apps=len(exclude), stats=s,
               ci=boot_ci(fits, THR, rng), null=perm_null(W, F1, N, fits, rng),
               timing=timing(fits, label),
               total_lost_f1=float(sum(r['drop'] for r in deg)),
               step_fraction_thr_range=[min(x['step_fraction'] for x in sweep), max(x['step_fraction'] for x in sweep)])
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()},
          'null', round(rec['null']['null_mean'], 3), flush=True)
    return rec


def main():
    rng = np.random.default_rng(0)
    res = dict(threshold=THR, n_perm=NPERM)
    # TLS, week-16 source, main backbone (paper population, = A3 'MM-w16')
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    cl = {c for c, r in fits.items() if r['drop'] > THR and r['step_wins'] and r['step_week'] in (25, 26)}
    lab = lambda w: f'2022-W{int(w):02d}'  # noqa: E731
    res['TLS'] = variant('TLS', W, F1, N, fits, set(), lab, rng, 'CESNET-TLS-Year22, week-16 source, weeks 17-52, 180 apps')
    res['TLS_wo_cluster'] = variant('TLS_wo_cluster', W, F1, N, fits, cl, lab, rng,
                                    'minus apps whose step changepoint is week 25 or 26 (22 June 2022)')
    # QUIC, source 2024-W41
    weeks, C, classes = B.panel('source_2024-W41')
    idx = {w: i for i, w in enumerate(weeks)}
    src = '2024-W41'
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    Wq = np.array([idx[w] for w in fwd], float)
    F1q = np.stack([B.f1(C[idx[w]]) for w in fwd])
    Nq = np.stack([C[idx[w]][3] for w in fwd])
    fq = fit_all(Wq, F1q, Nq, ref)
    labq = lambda w: weeks[int(w)]  # noqa: E731
    clq = {c for c, r in fq.items() if r['drop'] > THR and r['step_wins'] and weeks[int(r['step_week'])] == '2025-W08'}
    res['QUIC'] = variant('QUIC', Wq, F1q, Nq, fq, set(), labq, rng,
                          'CESNET-QUICEXT-25, source 2024-W41, 30 forward weeks, 50 apps')
    res['QUIC_wo_cluster'] = variant('QUIC_wo_cluster', Wq, F1q, Nq, fq, clq, labq, rng,
                                     'minus apps whose step changepoint is 2025-W08 (17 Feb 2025)')
    res['QUIC_cluster_apps'] = sorted(classes[c] for c in clq)
    res['TLS_cluster_n'] = len(cl)
    jdump(res, OUTJ)
    write_tables(res)


def write_tables(res):
    cols = [('TLS', 'TLS 2022'), ('TLS_wo_cluster', 'TLS w/o 22 Jun'), ('QUIC', 'QUIC 2024-25'), ('QUIC_wo_cluster', 'QUIC w/o 17 Feb')]

    def row(fn):
        return [fn(res[k]) for k, _ in cols]

    pct = lambda x: f'{100 * x:.0f}%'  # noqa: E731
    ci = lambda a: f'[{100 * a[0]:.0f}, {100 * a[1]:.0f}]'  # noqa: E731
    rows = [
        ('apps eligible / degraded', row(lambda r: f"{r['stats']['n_eligible']} / {r['stats']['n_degraded']}")),
        ('step apps', row(lambda r: f"{r['stats']['n_step']}")),
        ('step fraction [95% CI]', row(lambda r: f"{pct(r['stats']['step_fraction'])} {ci(r['ci']['step_fraction_ci95'])}")),
        ('share of lost F1 in steps [95% CI]', row(lambda r: f"{pct(r['stats']['lost_mass_share_step'])} {ci(r['ci']['mass_share_ci95'])}")),
        ('median transition width, step apps (weeks)', row(lambda r: f"{r['stats']['median_width_step']:.1f}"
                                                            if r['stats']['median_width_step'] >= 0.95 else f"{r['stats']['median_width_step']:.2f}")),
        ('shuffled-week control: step fraction (p)', row(lambda r: f"{pct(r['null']['null_mean'])} (p {r['null']['p_ge_observed']:.3f})")),
        ('step fraction, THR 0.10-0.25', row(lambda r: f"{pct(r['step_fraction_thr_range'][0])}-{pct(r['step_fraction_thr_range'][1])}")),
        ('distinct jump weeks / largest one-week share', row(lambda r: f"{r['timing']['n_distinct_step_weeks']} / {pct(r['timing']['top_week_share'])}")),
    ]
    head = [c for _, c in cols]
    md = ['# Anatomy side by side (THR 0.15; auto-generated by scripts/anatomy/p1_side_by_side.py)', '',
          f"Shuffled-week control: {res['n_perm']} permutations per variant. 'w/o' columns remove the apps whose step changepoint "
          f"falls in the co-timed cluster (TLS weeks 25-26: {res['TLS_cluster_n']} apps; QUIC 2025-W08: {len(res['QUIC_cluster_apps'])} apps).", '',
          '| | ' + ' | '.join(head) + ' |', '|---' * (len(head) + 1) + '|']
    md += [f'| {name} | ' + ' | '.join(v) + ' |' for name, v in rows]
    open(OUTT + '.md', 'w').write('\n'.join(md) + '\n')
    tex = ['% auto-generated by scripts/anatomy/p1_side_by_side.py', '\\begin{tabular}{lrrrr}', '\\toprule',
           ' & ' + ' & '.join(head) + ' \\\\', '\\midrule']
    tex += [name + ' & ' + ' & '.join(x.replace('%', '\\%') for x in v) + ' \\\\' for name, v in rows]
    tex += ['\\bottomrule', '\\end{tabular}']
    open(OUTT + '.tex', 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
