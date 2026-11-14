#!/usr/bin/env python
"""IMC27 STEP 2.1: TLS-Year22 vs QUICEXT-25 anatomy side by side (paper table).

Same canonical e4 procedure on both datasets (anat_common.fit_all / anatomy_stats; THR 0.15;
present = Ntrue >= 30): step fraction [app-bootstrap CI], share of lost F1 carried by step apps
[CI], median 10-90% transition width over STEP apps (and over all degraded apps), shuffled-week
control (each degraded app's week order permuted; NPERM permutations; p = share of permutations
with a step fraction >= the observed one), and how concentrated the jumps are in time.
Two step rules (review 2026-11-03): 'gated' = BIC step with a fitted loss at the step >= GATE (paper headline, user 2026-11-03;
the A2 taxonomy's gate) and 'bic' = BIC step only (the earlier rule, kept as sensitivity). CIs: app bootstrap ('ci') and
changepoint-week cluster bootstrap ('ci_cluster'). The 'w/o' columns remove the cluster's steps under each rule; for TLS the
cluster is the 22 June 2022 export/curation artifact (NUMBERS A9): steps in weeks 25-26 of apps with exposure >= 0.10.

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
from anat_common import ROOT, N_PRESENT, GATE, exposed_apps, fit_all, anatomy_stats, gate_steps, jdump, fit_step, fit_lin, bic  # noqa: E402
from a3_anatomy_robustness import from_cache, boot_ci, NBOOT  # noqa: E402
import b1_anatomy as B  # noqa: E402

THR = 0.15
NPERM = int(os.environ.get('NPERM', 1000))
OUTJ = f'{ROOT}/results/anatomy/paper/p1_side_by_side.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_side_by_side'


gated = gate_steps


def perm_null(W, F1, N, fits, rng):
    """Shuffled-week null for both step rules (BIC only, gated) from the same permutations."""
    present = (N >= N_PRESENT) & np.isfinite(F1)
    deg = [c for c, r in fits.items() if r['drop'] > THR]
    gf = gated(fits)
    obs = dict(bic=np.mean([fits[c]['step_wins'] for c in deg]), gated=np.mean([gf[c]['step_wins'] for c in deg]))
    wins = dict(bic=np.empty(NPERM), gated=np.empty(NPERM))
    for p in range(NPERM):
        k = g = 0
        for c in deg:
            m = present[:, c]
            x = W[m].astype(float)
            y = rng.permutation(F1[m, c])
            n = len(y)
            sse, _, pre, post = fit_step(x, y)
            win = bic(sse, n, 3) < bic(fit_lin(x, y), n, 2)
            k += win
            g += win and pre - post >= GATE
        wins['bic'][p], wins['gated'][p] = k / len(deg), g / len(deg)
    return {r: dict(null_mean=float(w.mean()), null_p95=float(np.percentile(w, 95)),
                    p_ge_observed=float((1 + (w >= obs[r]).sum()) / (1 + NPERM)), n_perm=NPERM) for r, w in wins.items()}


def cluster_ci(fits, rng):
    """Bootstrap over changepoint-week clusters: step apps sharing a step week form one cluster (co-timed jumps are
    not independent, e.g. the 15 QUIC apps of 2025-W08); every other degraded app is its own cluster."""
    deg = [r for r in fits.values() if r['drop'] > THR]
    key = [('w', r['step_week']) if r['step_wins'] else ('a', r['cls']) for r in deg]
    ks = sorted(set(key))
    d = np.array([[r['drop'] for r, k in zip(deg, key) if k == u] for u in ks], dtype=object)
    s = np.array([[float(r['step_wins']) for r, k in zip(deg, key) if k == u] for u in ks], dtype=object)
    frac, mass = np.empty(NBOOT), np.empty(NBOOT)
    for b in range(NBOOT):
        ix = rng.integers(0, len(ks), len(ks))
        dd, ss = np.concatenate(d[ix]), np.concatenate(s[ix])
        frac[b], mass[b] = ss.mean(), (dd * ss).sum() / dd.sum()
    return dict(n_clusters=len(ks), step_fraction_ci95=[float(np.percentile(frac, 2.5)), float(np.percentile(frac, 97.5))],
                mass_share_ci95=[float(np.percentile(mass, 2.5)), float(np.percentile(mass, 97.5))])


def timing(fits, label):
    st = [r for r in fits.values() if r['drop'] > THR and r['step_wins']]
    wk = [label(r['step_week']) for r in st]
    u, n = np.unique(wk, return_counts=True)
    top = int(n.argmax())
    return dict(n_distinct_step_weeks=int(len(u)), top_week=str(u[top]), top_week_n=int(n[top]),
                top_week_share=float(n[top] / len(st)), step_week_hist={str(a): int(b) for a, b in zip(u, n)})


def variant(name, W, F1, N, fits_full, exclude, label, rng, note):
    """exclude: {rule: cluster apps removed under that rule}."""
    rec, nulls = dict(name=name, note=note, headline='gated'), {}
    for rule in ('gated', 'bic'):
        fits = {c: r for c, r in fits_full.items() if c not in exclude[rule]}
        key = frozenset(exclude[rule])
        if key not in nulls:
            nulls[key] = perm_null(W, F1, N, fits, rng)
        f = gated(fits) if rule == 'gated' else fits
        deg = [r for r in f.values() if r['drop'] > THR]
        sweep = [anatomy_stats(f, t) for t in (0.10, 0.15, 0.20, 0.25)]
        rec[rule] = dict(n_removed_cluster_apps=len(exclude[rule]), total_lost_f1=float(sum(r['drop'] for r in deg)),
                         n_upward_bic_steps=sum(r['step_wins'] and r['step_post'] > r['step_pre'] for r in fits.values()
                                                if r['drop'] > THR),
                         stats=anatomy_stats(f, THR), ci=boot_ci(f, THR, rng), ci_cluster=cluster_ci(f, rng),
                         null=nulls[key][rule], timing=timing(f, label),
                         step_fraction_thr_range=[min(x['step_fraction'] for x in sweep), max(x['step_fraction'] for x in sweep)])
        print(name, rule, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec[rule]['stats'].items()},
              'null', round(rec[rule]['null']['null_mean'], 3), flush=True)
    return rec


def main():
    rng = np.random.default_rng(0)
    res = dict(threshold=THR, n_perm=NPERM)
    # TLS, week-16 source, main backbone (paper population, = A3 'MM-w16')
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    ex = exposed_apps()
    cl = {c for c, r in fits.items() if r['drop'] > THR and r['step_wins'] and r['step_week'] in (25, 26) and c in ex}
    cl = dict(bic=cl, gated={c for c in cl if fits[c]['step_pre'] - fits[c]['step_post'] >= GATE})
    lab = lambda w: f'2022-W{int(w):02d}'  # noqa: E731
    res['TLS'] = variant('TLS', W, F1, N, fits, dict(bic=set(), gated=set()), lab, rng, 'CESNET-TLS-Year22, week-16 source, weeks 17-52, 180 apps')
    res['TLS_wo_cluster'] = variant('TLS_wo_cluster', W, F1, N, fits, cl, lab, rng,
                                    'minus exposed apps (A9) whose step changepoint is week 25 or 26 (22 June 2022 artifact)')
    # QUIC, source 2024-W41
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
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
    clq = dict(bic=clq, gated={c for c in clq if fq[c]['step_pre'] - fq[c]['step_post'] >= GATE})
    res['QUIC'] = variant('QUIC', Wq, F1q, Nq, fq, dict(bic=set(), gated=set()), labq, rng,
                          'CESNET-QUICEXT-25, source 2024-W41, 30 forward weeks, 50 apps')
    res['QUIC_wo_cluster'] = variant('QUIC_wo_cluster', Wq, F1q, Nq, fq, clq, labq, rng,
                                     'minus apps whose step changepoint is 2025-W08 (17 Feb 2025)')
    res['QUIC_cluster_apps'] = {k: sorted(classes[c] for c in v) for k, v in clq.items()}
    res['TLS_cluster_n'] = {k: len(v) for k, v in cl.items()}
    jdump(res, OUTJ)
    write_tables(res)


def write_tables(res):
    cols = [('TLS', 'TLS 2022'), ('TLS_wo_cluster', 'TLS w/o 22 Jun artifact steps'), ('QUIC', 'QUIC 2024-25'), ('QUIC_wo_cluster', 'QUIC w/o 17 Feb')]

    def row(fn):
        return [fn(res[k]) for k, _ in cols]

    pct = lambda x: f'{100 * x:.0f}%'  # noqa: E731
    ci = lambda a: f'[{100 * a[0]:.0f}, {100 * a[1]:.0f}]'  # noqa: E731
    rows = [('apps eligible / degraded', row(lambda r: f"{r['gated']['stats']['n_eligible']} / {r['gated']['stats']['n_degraded']}")),
            ('total lost F1 (sum of drops)', row(lambda r: f"{r['gated']['total_lost_f1']:.1f}"))]
    for tag, g in ((f'step (loss >= {GATE:.2f})', lambda r: r['gated']), ('sensitivity, BIC step only', lambda r: r['bic'])):
        rows += [
            (f'{tag}: step apps', row(lambda r: f"{g(r)['stats']['n_step']}")),
            (f'{tag}: step fraction [cluster CI]', row(lambda r: f"{pct(g(r)['stats']['step_fraction'])} {ci(g(r)['ci_cluster']['step_fraction_ci95'])}")),
            (f'{tag}: share of lost F1 in steps [cluster CI]', row(lambda r: f"{pct(g(r)['stats']['lost_mass_share_step'])} {ci(g(r)['ci_cluster']['mass_share_ci95'])}")),
            (f'{tag}: shuffled-week control (p)', row(lambda r: f"{pct(g(r)['null']['null_mean'])} (p {g(r)['null']['p_ge_observed']:.3f})")),
            (f'{tag}: step fraction, THR 0.10-0.25', row(lambda r: f"{pct(g(r)['step_fraction_thr_range'][0])}-{pct(g(r)['step_fraction_thr_range'][1])}")),
            (f'{tag}: distinct jump weeks / largest one-week share', row(lambda r: f"{g(r)['timing']['n_distinct_step_weeks']} / {pct(g(r)['timing']['top_week_share'])}")),
        ]
    rows += [('BIC steps that go up (not losses)', row(lambda r: f"{r['bic']['n_upward_bic_steps']}")),
             ('median transition width, step apps (weeks)', row(lambda r: f"{r['gated']['stats']['median_width_step']:.1f}"
                                                              if r['gated']['stats']['median_width_step'] >= 0.95 else '< 1 (one weekly interval)'))]
    head = [c for _, c in cols]
    md = ['# Anatomy side by side (THR 0.15; auto-generated by scripts/anatomy/p1_side_by_side.py)', '',
          f"Shuffled-week control: {res['n_perm']} permutations per variant. 'w/o' columns remove the apps whose step changepoint "
          f"falls in the co-timed cluster (TLS weeks 25-26: {res['TLS_cluster_n']['gated']} step apps, {res['TLS_cluster_n']['bic']} under BIC only; "
          f"QUIC 2025-W08: {len(res['QUIC_cluster_apps']['gated'])}).",
          f"Step = the step model beats the ramp by BIC and the fitted F1 loss at the step is >= {GATE:.2f} (the A2 taxonomy's pre-registered",
          "gate); 'BIC step only' rows are the earlier, looser rule. CIs bootstrap changepoint-week clusters (co-timed steps resampled together;",
          "app bootstrap in the JSON).",
          'Weekly data cannot resolve a transition shorter than one week.', '',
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
