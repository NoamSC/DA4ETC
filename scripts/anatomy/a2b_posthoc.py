#!/usr/bin/env python
"""A2b: POST-HOC diagnostics on the pre-registered A2 taxonomy (labelled post hoc;
the pre-registered classification in results/anatomy/a2_taxonomy.json is unchanged).

1. Confinement (client / endpoint / mixed calls): is the recall loss confined to the
   emergent fingerprints / ASNs? Recall drop of post flows with unchanged JA3 AND ASN
   (cell U) vs the app's pre recall. confined iff drop_U <= 0.10; untestable iff the U
   cell holds < 5% of post flows. Not confined -> "client/endpoint + same-print change".
2. Echo check (collateral calls): which true apps supply the extra false positives
   (pred == app, true != app) after t*, and did that donor itself jump within +-1 week
   (step app, drop > 0.15)? -> the app's F1 step is an echo of another app's jump.
3. Long-range window for ramp apps: pre = weeks 17-19, post = 50-52 (a +-3-week window
   cannot see a gradual hand-off). Same classifier and parameters as the main run.
Outputs: results/anatomy/a2b_posthoc.json, .md
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_jump_taxonomy as A  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402

OUT = f'{ROOT}/results/anatomy/a2b_posthoc'
RAMP_CACHE = f'{ROOT}/results/anatomy/a2_cache_ramp'
PRE_LR, POST_LR = [17, 18, 19], [50, 51, 52]


def confinement(rep):
    out = {}
    for c, m in rep['main']['step']['apps'].items():
        if m['class'] not in ('client', 'endpoint', 'mixed'):
            continue
        sU = m['post_share_U']
        if sU < 0.05:
            out[m['app']] = dict(cls=m['class'], s_U=sU, verdict='untestable (<5% unchanged flows)')
            continue
        dU = m['contrib']['U'] / sU          # = R_pre - R_post(U)
        out[m['app']] = dict(cls=m['class'], s_U=sU, R_pre=m['R_pre'], drop_U=dU,
                             verdict='confined' if dU <= 0.10 else 'NOT confined (same-print flows also fail)')
    return out


def echo(rep, fits, names):
    STATIC = f'{ROOT}/{A.STATIC}'
    conf = {}

    def fp_by_donor(c, weeks):
        v = np.zeros(A.NCLS if hasattr(A, 'NCLS') else 180)
        for w in weeks:
            z = np.load(f'{STATIC}/WEEK-2022-{w:02d}.npz')
            t, p = z['true_labels'], z['pred_labels']
            m = (p == c) & (t != c)
            v += np.bincount(t[m], minlength=180)[:180]
        return v / max(len(weeks), 1)
    steps = {d: r for d, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    for s in ('step', 'ramp'):
        for c, m in rep['main'][s]['apps'].items():
            if m['class'] != 'collateral':
                continue
            c = int(c)
            pre = fp_by_donor(c, m['pre_weeks'])
            post = fp_by_donor(c, m['post_weeks'])
            inc = np.clip(post - pre, 0, None)
            if inc.sum() <= 0:
                conf[m['app']] = dict(set=s, verdict='no FP increase')
                continue
            d = int(np.argmax(inc))
            dj = steps.get(d)
            near = dj is not None and abs(dj['step_week'] - m['t']) <= 1
            conf[m['app']] = dict(set=s, t=m['t'], drop=m['drop'], donor=names[d],
                                  top_donor_share=float(inc[d] / inc.sum()),
                                  donor_step_week=None if dj is None else dj['step_week'],
                                  verdict='echo of donor jump (+-1 wk)' if near else
                                  ('donor jumped, not within +-1 wk' if dj is not None else 'donor not a step app'))
    return conf


def ramp_longrange(fits, names):
    ramp = [c for c, r in fits.items() if r['drop'] > A.MAIN['thr'] and not r['step_wins']]
    A.build(PRE_LR + POST_LR, apps_for_week=lambda w: ramp, cache_dir=RAMP_CACHE)
    cache = A.load_cache(RAMP_CACHE)
    cnt, _ = A.static_fits()
    rng = np.random.default_rng(0)
    rows = {}
    for c in ramp:
        m = A.app_metrics(cache, cnt, c, PRE_LR[-1] + 1, 3, A.MAIN['rho'], A.MAIN, rng, {},
                          pre_w=PRE_LR, post_w=POST_LR)
        m['class'] = A.classify(m, A.MAIN)
        m['drop'] = fits[c]['drop']
        m['app'] = names[c]
        rows[c] = m
    tot = sum(m['drop'] for m in rows.values())
    summ = {k: dict(n=sum(m['class'] == k for m in rows.values()),
                    mass_share=sum(m['drop'] for m in rows.values() if m['class'] == k) / tot)
            for k in A.CLASSES}
    return dict(n_apps=len(rows), summary=summ, apps=rows)


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(A.DATASET))
    names = {v: k for k, v in n2i.items()}
    rep = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))
    _, fits = A.static_fits()
    res = dict(note='POST-HOC diagnostics; pre-registered A2 classes unchanged',
               confinement=confinement(rep), echo=echo(rep, fits, names))
    print('confinement', {k: v['verdict'] for k, v in res['confinement'].items()}, flush=True)
    ev = [v['verdict'] for v in res['echo'].values()]
    print('echo', {k: ev.count(k) for k in set(ev)}, flush=True)
    res['ramp_longrange'] = ramp_longrange(fits, names)
    print('ramp long-range', {k: v['n'] for k, v in res['ramp_longrange']['summary'].items()}, flush=True)
    jdump(res, OUT + '.json')
    write_md(res, rep)


def write_md(res, rep):
    f = A.f
    L = ['# A2b post-hoc diagnostics (auto-generated; NOT pre-registered)', '',
         '## 1. Confinement of client/endpoint/mixed calls', '', '| app | class | unchanged-cell share of post flows | recall drop of unchanged cell | verdict |',
         '|---|---|---|---|---|']
    for a, v in res['confinement'].items():
        L.append(f"| {a} | {A.dn(v['cls'])} | {f(v['s_U'])} | {f(v.get('drop_U'))} | {v['verdict']} |")
    L += ['', '## 2. Echo check for collateral calls', '']
    for s in ('step', 'ramp'):
        rows = {a: v for a, v in res['echo'].items() if v['set'] == s}
        ev = [v['verdict'] for v in rows.values()]
        mass = {}
        for v in rows.values():
            mass[v['verdict']] = mass.get(v['verdict'], 0) + v.get('drop', 0)
        L.append(f"- {s} set: {len(rows)} collateral apps; " + '; '.join(
            f"{k}: {ev.count(k)} apps (drop mass {mass.get(k, 0):.2f})" for k in sorted(set(ev))))
    L += ['', '| app | set | t* | top FP donor | donor share of FP increase | donor step week | verdict |', '|---|---|---|---|---|---|---|']
    for a, v in sorted(res['echo'].items(), key=lambda kv: -kv[1].get('drop', 0)):
        L.append(f"| {a} | {v['set']} | {v.get('t', '')} | {v.get('donor', '')} | {f(v.get('top_donor_share'))} | "
                 f"{v.get('donor_step_week', '')} | {v['verdict']} |")
    r = res['ramp_longrange']
    L += ['', f"## 3. Ramp apps, long-range window (pre wk 17-19 vs post wk 50-52), n={r['n_apps']}", '',
          '| class | n | lost-F1 mass share |', '|---|---|---|']
    for k in A.CLASSES:
        L.append(f"| {A.dn(k)} | {r['summary'][k]['n']} | {f(r['summary'][k]['mass_share'])} |")
    z = [m for m in r['apps'].values() if m['app'] in ('zoom', 'netflix')]
    for m in z:
        sh = m.get('shares', {})
        L.append(f"\n{m['app']}: class {A.dn(m['class'])}, dF1 {f(m.get('dF1'))}, prec share {f(m.get('prec_share'))}, "
                 f"L_R {f(m.get('L_R'))}, shares client/endpoint/unch {f(sh.get('client'))}/{f(sh.get('endpoint'))}/"
                 f"{f(sh.get('unch'))}, TVD asn {f(m.get('tvd_asn'))}")
    with open(OUT + '.md', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    if '--render' in sys.argv:
        write_md(json.load(open(OUT + '.json')), None)
    else:
        main()
