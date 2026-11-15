#!/usr/bin/env python
"""P25 (night N27): corrected TLS anatomy (NUMBERS A9) also without the week-50 steps (collection change after the
12-13 Dec 2022 outage, p23 / N22), so every TLS headline number exists in both versions.

Exclusion mirrors A9 exactly: A9 removes the steps in weeks 25-26 of apps exposed to the 22 June artifact (exposure >= 0.10);
here we also remove the steps at week 50 of apps exposed to the week-50 change. Week-50 exposure = share of the app's flows
lost at the change, 1 - flows(14-18 Dec) / flows(7-11 Dec) (Wed-Sun, all flows, p23 daily cache), threshold 0.10 as A9.
A second variant removes every week-50 step (N22's choice, no exposure gate). A third removes the week-50 steps whose
collection mechanism p25_w50_collection.py shows (MECH: all but accuweather, whose recall falls on unchanged cells in every
histogram class).
  p1: step share, lost-F1 share, shuffled control, app and cluster CIs, THR range, timing (p1_side_by_side.variant; the
      first two variants are run in p1's rng order and checked against p1_side_by_side.json);
  p2: cause shares on the A2 step apps (p2_taxonomy_table.summarize);
  p6: same-ASN co-jump (a10 test, p6 sets in p6's rng order, checked against p6_cojump.json, then the new sets).
Output: results/anatomy/paper/p25_w50_anatomy.json
"""
import json
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, N_PRESENT, GATE, W50_MECH, exposed_apps, fit_all, jdump  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402
import p1_side_by_side as P1  # noqa: E402
import p2_taxonomy_table as P2  # noqa: E402
import a10_tls_asn_cojump as A10  # noqa: E402

OUT = f'{ROOT}/results/anatomy/paper/p25_w50_anatomy.json'
CDIR = f'{ROOT}/results/anatomy/cache/p23'
EXP_THR = 0.10
MECH = list(W50_MECH)   # the switch list of p10/p12 (anat_common; N30)


def exposure_w50():
    tot = lambda d0: sum(np.load(f'{CDIR}/tls_{d0 + timedelta(i)}.npz')['A_app'][:, 0] for i in range(5))  # noqa: E731
    pre, post, ctl = tot(date(2022, 12, 7)), tot(date(2022, 12, 14)), tot(date(2022, 11, 30))
    return 1 - post / np.maximum(pre, 1), 1 - pre / np.maximum(ctl, 1), pre


def main():
    lm = json.load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'))
    names = {v: k for k, v in lm.items()}
    e50, ectl, pre_n = exposure_w50()
    ex50 = {c for c in range(len(e50)) if e50[c] >= EXP_THR}
    res = dict(exposure_rule='1 - flows(14-18 Dec) / flows(7-11 Dec) >= 0.10', threshold=P1.THR, gate=GATE,
               exposure_all_apps=dict(median=float(np.median(e50[pre_n > 0])), share_ge_thr=float(np.mean(e50[pre_n > 0] >= EXP_THR)),
                                      control_median=float(np.median(ectl[pre_n > 0])),
                                      control_share_ge_thr=float(np.mean(ectl[pre_n > 0] >= EXP_THR))))
    # ---------------- p1
    rng = np.random.default_rng(0)
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    ex = exposed_apps()
    deg_step = lambda c, r: r['drop'] > P1.THR and r['step_wins']  # noqa: E731
    cl = {c for c, r in fits.items() if deg_step(c, r) and r['step_week'] in (25, 26) and c in ex}
    w50_all = {c for c, r in fits.items() if deg_step(c, r) and r['step_week'] == 50}
    w50_exp = w50_all & ex50
    w50_mech = {c for c in w50_all if names[c] in MECH}
    assert len(w50_mech) == len(MECH)
    res['w50_step_apps'] = {names[c]: dict(exposure=float(e50[c]), control_week_loss=float(ectl[c]), exposed=c in ex50,
                                           gated=fits[c]['step_pre'] - fits[c]['step_post'] >= GATE,
                                           step_loss=float(fits[c]['step_pre'] - fits[c]['step_post']), drop=float(fits[c]['drop']))
                            for c in sorted(w50_all)}
    gate = lambda s: {c for c in s if fits[c]['step_pre'] - fits[c]['step_post'] >= GATE}  # noqa: E731
    lab = lambda w: f'2022-W{int(w):02d}'  # noqa: E731
    V = {}
    V['TLS'] = P1.variant('TLS', W, F1, N, fits, dict(bic=set(), gated=set()), lab, rng, 'all apps')
    V['A9'] = P1.variant('A9', W, F1, N, fits, dict(bic=cl, gated=gate(cl)), lab, rng, 'w/o 22 June artifact steps (A9)')
    V['A9_w50exp'] = P1.variant('A9_w50exp', W, F1, N, fits, dict(bic=cl | w50_exp, gated=gate(cl | w50_exp)), lab, rng,
                                'A9 and w/o week-50 steps of apps exposed to the week-50 change')
    V['A9_w50all'] = P1.variant('A9_w50all', W, F1, N, fits, dict(bic=cl | w50_all, gated=gate(cl | w50_all)), lab, rng,
                                'A9 and w/o every week-50 step')
    V['A9_w50mech'] = P1.variant('A9_w50mech', W, F1, N, fits, dict(bic=cl | w50_mech, gated=gate(cl | w50_mech)), lab, rng,
                                 'A9 and w/o the week-50 steps with a collection mechanism (all but accuweather)')
    p1 = json.load(open(P1.OUTJ))
    for a, b in (('TLS', 'TLS'), ('A9', 'TLS_wo_cluster')):
        for k in ('step_fraction', 'lost_mass_share_step'):
            assert abs(V[a]['gated']['stats'][k] - p1[b]['gated']['stats'][k]) < 1e-12, (a, k)
        res.setdefault('p1_reproduced', {})[a] = dict(ci_cluster_equal=V[a]['gated']['ci_cluster'] == p1[b]['gated']['ci_cluster'],
                                                       null_equal=V[a]['gated']['null'] == p1[b]['gated']['null'])
    res['p1'] = V
    # ---------------- p2
    tls = json.load(open(f'{P2.B}/a2_taxonomy.json'))['main']['step']['apps']
    a9 = lambda v, k: v['t'] in (25, 26) and int(k) in ex  # noqa: E731
    res['p2'] = dict(TLS=P2.summarize(tls), A9=P2.summarize({k: v for k, v in tls.items() if not a9(v, k)}),
                     A9_w50exp=P2.summarize({k: v for k, v in tls.items() if not a9(v, k) and not (v['t'] == 50 and int(k) in ex50)}),
                     A9_w50all=P2.summarize({k: v for k, v in tls.items() if not a9(v, k) and v['t'] != 50}),
                     A9_w50mech=P2.summarize({k: v for k, v in tls.items() if not a9(v, k) and not (v['t'] == 50 and v['app'] in MECH)}),
                     w50_a2_classes={v['app']: v['class'] for v in tls.values() if v['t'] == 50})
    p2 = json.load(open(P2.OUTJ))
    for k, _ in P2.ORDER:
        assert abs(res['p2']['A9']['classes'][k]['mass_share'] - p2['TLS_wo_22Jun']['classes'][k]['mass_share']) < 1e-12, k
    # ---------------- p6 (TLS sets, p6 order and rng)
    present = (N >= N_PRESENT) & np.isfinite(F1)
    step = {c: r for c, r in fits.items() if deg_step(c, r)}
    pinned = set()
    for c, r in step.items():
        x = W[present[:, c]]
        if r['step_week'] in (x[2], x[len(x) - 3]):
            pinned.add(c)
    labs, asn = [], []
    for w in range(16, 21):
        m = np.load(f'{A10.META}/WEEK-2022-{w:02d}.npz')
        labs.append(m['label'])
        asn.append(m['dst_asn'])
    df = pd.DataFrame({'c': np.concatenate(labs), 'asn': np.concatenate(asn)})
    df = df[df['c'].isin(list(step))]
    top = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).index[0])
    shr = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    dom = {c: top[c] for c in step if c in top.index and shr[c] >= 0.5}
    apps = sorted(dom)
    wk = np.array([step[c]['step_week'] for c in apps])
    grp = np.array([dom[c] for c in apps])
    big = np.array([step[c]['step_pre'] - step[c]['step_post'] >= GATE for c in apps])
    pin = np.array([c in pinned for c in apps])
    c22 = np.isin(wk, [25, 26])
    unexp = ~np.isin(apps, list(ex))
    w50e = (wk == 50) & np.isin(apps, list(ex50))
    w50a = wk == 50
    w50m = (wk == 50) & np.isin(apps, list(w50_mech))
    sets = [('all step apps (a10)', np.ones(len(apps), bool)), ('without weeks 25-26 (a10)', ~c22),
            ('without boundary-pinned changepoints', ~pin), ('without boundary-pinned, without weeks 25-26', ~pin & ~c22),
            (f'step >= {GATE:.2f}', big), (f'step >= {GATE:.2f}, without weeks 25-26', big & ~c22),
            (f'step >= {GATE:.2f}, without boundary-pinned', big & ~pin),
            (f'step >= {GATE:.2f}, without boundary-pinned, without weeks 25-26', big & ~pin & ~c22),
            (f'step >= {GATE:.2f}, without 22 June artifact steps (A9)', big & ~(c22 & ~unexp)),
            (f'step >= {GATE:.2f}, unexposed apps (22 June artifact, A9)', big & unexp),
            (f'step >= {GATE:.2f}, A9 and without exposed week-50 steps', big & ~(c22 & ~unexp) & ~w50e),
            (f'step >= {GATE:.2f}, A9 and without all week-50 steps', big & ~(c22 & ~unexp) & ~w50a),
            (f'step >= {GATE:.2f}, unexposed apps, without all week-50 steps', big & unexp & ~w50a),
            (f'step >= {GATE:.2f}, A9 and without week-50 steps with a collection mechanism', big & ~(c22 & ~unexp) & ~w50m)]
    rng = np.random.default_rng(0)
    res['p6'] = dict(n_step_apps=len(step), n_with_dominant_asn=len(apps),
                     w50_dominant_asn={names[c]: int(dom[c]) for c in apps if step[c]['step_week'] == 50}, sets={})
    for name, m in sets:
        t = A10.test(wk[m], grp[m], rng)
        for v in t.values():
            v['p_plus1'] = (1 + round(v['p_value'] * A10.NPERM)) / (1 + A10.NPERM)
        res['p6']['sets'][name] = dict(n_apps=int(m.sum()), **t)
        print(name, int(m.sum()), {k: (round(v['ratio_to_null'] or 0, 2), round(v['p_plus1'], 4)) for k, v in t.items()}, flush=True)
    p6 = json.load(open(P1.OUTJ.replace('p1_side_by_side', 'p6_cojump')))
    k9 = f'step >= {GATE:.2f}, without 22 June artifact steps (A9)'
    res['p6_reproduced'] = res['p6']['sets'][k9]['tol0']['ratio_to_null'] == p6['sets'][k9]['tol0']['ratio_to_null']
    jdump(res, OUT)
    print('wrote', OUT, res['p1_reproduced'], res['p6_reproduced'])


if __name__ == '__main__':
    main()
