#!/usr/bin/env python
"""IMC27 review 2026-11-03: TLS same-ASN co-jump test (a10_tls_asn_cojump.py) with robustness variants for the paper.

Same procedure as a10 (step apps from the canonical e4 fits, dominant DST_ASN >= 50% of the app's flows in weeks 16-20,
changepoints permuted across apps with ASN labels fixed, 10,000 permutations), imported unchanged. Added:
  - p with the +1 correction: (1 + #null >= observed) / (1 + NPERM), as in p1;
  - without boundary-pinned apps: changepoint at the first or last index the step fit allows ([2, n-3] of the app's
    present weeks), where the fit puts a step it cannot place further out (e.g. a late-December decline -> week 50);
  - step >= 0.10 (fitted loss at the step, the A2 taxonomy's gate), with and without weeks 25-26;
  - QUIC (CESNET-QUICEXT-25, source 2024-W41, p1's fits): dominant DST_ASN over the app's flows in the taxonomy cache
    (results/anatomy/quic/tax_cache, step apps only), with and without 2025-W08; changepoints are week indices.
Output: results/anatomy/paper/p6_cojump.json, figs/anatomy/paper/tab_cojump.md (ASN numbers and counts only).
Run (CPU): python scripts/anatomy/p6_cojump.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, N_PRESENT, GATE, exposed_apps, fit_all, jdump, md_to_tex  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402
import a10_tls_asn_cojump as A10  # noqa: E402
import b1_anatomy as B  # noqa: E402

THR = 0.15
OUTJ = f'{ROOT}/results/anatomy/paper/p6_cojump.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_cojump.md'


def main():
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    present = (N >= N_PRESENT) & np.isfinite(F1)
    step = {c: r for c, r in fits.items() if r['drop'] > THR and r['step_wins']}
    pinned = set()
    for c, r in step.items():
        x = W[present[:, c]]
        if r['step_week'] in (x[2], x[len(x) - 3]):
            pinned.add(c)
    lab, asn = [], []
    for w in range(16, 21):
        m = np.load(f'{A10.META}/WEEK-2022-{w:02d}.npz')
        lab.append(m['label'])
        asn.append(m['dst_asn'])
    df = pd.DataFrame({'c': np.concatenate(lab), 'asn': np.concatenate(asn)})
    df = df[df['c'].isin(list(step))]
    top = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).index[0])      # as a10
    shr = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    dom = {c: top[c] for c in step if c in top.index and shr[c] >= 0.5}
    apps = sorted(dom)
    wk = np.array([step[c]['step_week'] for c in apps])
    grp = np.array([dom[c] for c in apps])
    big = np.array([step[c]['step_pre'] - step[c]['step_post'] >= GATE for c in apps])
    pin = np.array([c in pinned for c in apps])
    c22 = np.isin(wk, [25, 26])
    unexp = ~np.isin(apps, list(exposed_apps()))                 # 22 June artifact (A9)
    sets = [('all step apps (a10)', np.ones(len(apps), bool)), ('without weeks 25-26 (a10)', ~c22),
            ('without boundary-pinned changepoints', ~pin), ('without boundary-pinned, without weeks 25-26', ~pin & ~c22),
            (f'step >= {GATE:.2f}', big), (f'step >= {GATE:.2f}, without weeks 25-26', big & ~c22),
            (f'step >= {GATE:.2f}, without boundary-pinned', big & ~pin),
            (f'step >= {GATE:.2f}, without boundary-pinned, without weeks 25-26', big & ~pin & ~c22),
            (f'step >= {GATE:.2f}, without 22 June artifact steps (A9)', big & ~(c22 & ~unexp)),
            (f'step >= {GATE:.2f}, unexposed apps (22 June artifact, A9)', big & unexp)]
    rng = np.random.default_rng(0)
    res = dict(n_step_apps=len(step), n_with_dominant_asn=len(apps), n_boundary_pinned=int(pin.sum()),
               pinned_weeks=sorted(int(w) for w in wk[pin]), n_perm=A10.NPERM, sets={})
    for name, m in sets:
        t = A10.test(wk[m], grp[m], rng)
        for v in t.values():
            v['p_plus1'] = (1 + round(v['p_value'] * A10.NPERM)) / (1 + A10.NPERM)
        res['sets'][name] = dict(n_apps=int(m.sum()), **t)
        print(name, int(m.sum()), {k: (round(v['ratio_to_null'] or 0, 2), round(v['p_plus1'], 4)) for k, v in t.items()}, flush=True)
    # QUIC: same test on the 2024-W41 source (fits as in p1)
    weeks, C, _ = B.panel(B.Q.SRC_RUN)
    idx = {w: i for i, w in enumerate(weeks)}
    ref = np.where(C[idx['2024-W41']][3] > 0, B.f1(C[idx['2024-W41']]), np.nan)
    fwd = [w for w in weeks if w > '2024-W41' and w not in B.EXCL]
    fq = fit_all(np.array([idx[w] for w in fwd], float), np.stack([B.f1(C[idx[w]]) for w in fwd]),
                 np.stack([C[idx[w]][3] for w in fwd]), ref)
    qstep = {c: r for c, r in fq.items() if r['drop'] > THR and r['step_wins'] and r['step_pre'] - r['step_post'] >= GATE}
    tc = [np.load(f'{ROOT}/results/anatomy/quic/tax_cache/{f}') for f in sorted(os.listdir(f'{ROOT}/results/anatomy/quic/tax_cache'))]
    qdf = pd.DataFrame({'c': np.concatenate([z['label'] for z in tc]), 'asn': np.concatenate([z['asn'] for z in tc])})
    qdf = qdf[qdf['c'].isin(list(qstep))]
    qtop = qdf.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).index[0])
    qshr = qdf.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    qapps = sorted(c for c in qstep if c in qtop.index and qshr[c] >= 0.5)
    qwk = np.array([qstep[c]['step_week'] for c in qapps])
    qgrp = np.array([qtop[c] for c in qapps])
    w08 = qwk == idx['2025-W08']
    for name, m in ((f'QUIC: step >= {GATE:.2f}', np.ones(len(qapps), bool)), (f'QUIC: step >= {GATE:.2f}, without 2025-W08', ~w08)):
        t = A10.test(qwk[m], qgrp[m], rng)
        for v in t.values():
            v['p_plus1'] = (1 + round(v['p_value'] * A10.NPERM)) / (1 + A10.NPERM)
        res['sets'][name] = dict(n_apps=int(m.sum()), **t)
        print(name, int(m.sum()), {k: (round(v['ratio_to_null'] or 0, 2), round(v['p_plus1'], 4)) for k, v in t.items()}, flush=True)
    res['quic'] = dict(n_step_apps=len(qstep), n_with_dominant_asn=len(qapps), asns={str(a): int((qgrp == a).sum()) for a in np.unique(qgrp)})
    jdump(res, OUTJ)
    L = ['# TLS same-ASN co-jump with robustness variants (auto-generated by scripts/anatomy/p6_cojump.py)', '',
         f"Step apps {len(step)} (drop > {THR}, BIC step); with a dominant DST_ASN (>= 50% of flows, weeks 16-20) {len(apps)}; "
         f"boundary-pinned changepoints {int(pin.sum())} (weeks {', '.join(str(w) for w in res['pinned_weeks'])}).",
         f"Null: changepoints permuted across apps, ASN labels fixed, {A10.NPERM} permutations; p = (1 + #null >= observed) / (1 + n).", '',
         '| set | apps | same-ASN pairs | same week: rate / null, ratio, p | +-1 week: rate / null, ratio, p |', '|---|---|---|---|---|']
    for name, x in res['sets'].items():
        cell = lambda v: f"{v['same_asn_rate']:.3f} / {v['null_mean']:.3f}, {v['ratio_to_null'] or 0:.2f}x, {v['p_plus1']:.4f}"  # noqa: E731
        L.append(f"| {name} | {x['n_apps']} | {x['tol0']['same_asn_pairs']} | {cell(x['tol0'])} | {cell(x['tol1'])} |")
    os.makedirs(os.path.dirname(OUTT), exist_ok=True)
    open(OUTT, 'w').write('\n'.join(L) + '\n')
    open(OUTT.replace('.md', '.tex'), 'w').write(md_to_tex(L, 'scripts/anatomy/p6_cojump.py'))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
