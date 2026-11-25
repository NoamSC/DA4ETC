#!/usr/bin/env python
"""Talk C1-C6: look-ups on the paper's anatomy, recomputed with the paper's own code (no new rule).

Population = Table 2: CESNET-TLS-Year22 week-16 model without the 22 June and week-50 artifact steps
(p30_hero_candidates.anatomy, asserted against p25_w50_anatomy.json), CESNET-QUICEXT-25 source_final 2024-W41
(p30_hero_candidates.quic_anatomy, asserted against p1_side_by_side.json). Fits = anat_common.fit_all (e4 functions).
  C1 transition time of step apps: trans_weeks_10_90 = 10-90% width of the 4-parameter logistic (e4 fit_sigmoid)
  C2 lost F1 in steps = sum(drop, step apps) / sum(drop, degraded apps) (anat_common.anatomy_stats)
  C3 QUIC without the 2025-W08 apps (p1 'QUIC_wo_cluster' rule: apps whose step changepoint is 2025-W08 removed)
  C4 n weeks per app, k, break-week search (values from the fits)
  C5 apps tracked: eligibility funnel 180 -> 153 (TLS), 50 -> 50 (QUIC)
  C6 TLS step weeks with their step-app counts
Output: talk_assets/data/c_lookups.json
Run (repo root): python talk_assets/scripts/c_lookups.py
"""
import collections
import json
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import p30_hero_candidates as H  # noqa: E402
from anat_common import fit_all, gate_steps, exposed_apps, w50_steps, N_PRESENT, GATE, MIN_WEEKS, jdump  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402

out = {}


def width_stats(w):
    w = np.array(w, float)
    f = w[np.isfinite(w)]
    q1, med, q3 = np.percentile(f, [25, 50, 75])
    return dict(n=len(w), n_finite=len(f), median=float(med), q1=float(q1), q3=float(q3), iqr_width=float(q3 - q1),
                n_le_1wk=int((f <= 1.0).sum()), share_le_1wk=float((f <= 1.0).mean()), n_le_2wk=int((f <= 2.0).sum()),
                max=float(f.max()))


def anat(fits, steps):
    deg = [c for c, r in fits.items() if r['drop'] > 0.15]
    d = np.array([fits[c]['drop'] for c in deg])
    s = np.array([c in steps for c in deg])
    return dict(degraded=len(deg), step=int(s.sum()), share=float(s.mean()), lost_step=float(d[s].sum()),
                lost_all=float(d.sum()), lost_share=float(d[s].sum() / d.sum()))


# ---------------- TLS
W, F1, N, ref, ft, st, chk = H.anatomy()
names = H.app_names()
out['tls'] = dict(C1=width_stats([ft[c]['trans_weeks_10_90'] for c in st]),
                  C1_all_degraded=width_stats([ft[c]['trans_weeks_10_90'] for c, r in ft.items() if r['drop'] > 0.15]),
                  C2=anat(ft, set(st)))
cw = collections.Counter(ft[c]['step_week'] for c in st)
out['tls']['C6'] = dict(n_step_weeks=len(cw), weeks={int(w): int(n) for w, n in sorted(cw.items())},
                        max_count=int(max(cw.values())), max_weeks=[int(w) for w, n in cw.items() if n == max(cw.values())],
                        apps={int(w): sorted(names[c] for c in st if ft[c]['step_week'] == w) for w in sorted(cw)})
deg = [c for c, r in ft.items() if r['drop'] > 0.15]
out['tls']['C4'] = dict(forward_weeks=len(W), n_weeks_degraded=dict(min=int(min(ft[c]['n_weeks'] for c in deg)),
                        median=float(np.median([ft[c]['n_weeks'] for c in deg])), max=int(max(ft[c]['n_weeks'] for c in deg))),
                        n_weeks_step=dict(min=int(min(ft[c]['n_weeks'] for c in st)), median=float(np.median([ft[c]['n_weeks'] for c in st]))))
# C5 funnel (the steps p30.anatomy applies, counted one by one)
present = (N >= N_PRESENT) & np.isfinite(F1)
npres = present.sum(0)
fin = np.isfinite(ref)
all_fits = fit_all(W, F1, N, ref)
ex = exposed_apps()
a9 = {c for c, r in all_fits.items() if c in ex and r['step_wins'] and r['step_week'] in (25, 26) and r['drop'] > 0.15
      and r['step_pre'] - r['step_post'] >= GATE}
rest = {c: r for c, r in all_fits.items() if c not in a9}
w50 = {c for c in w50_steps(rest) if rest[c]['step_pre'] - rest[c]['step_post'] >= GATE}
out['tls']['C5'] = dict(apps=F1.shape[1], ref_finite=int(fin.sum()), ref_nan=int((~fin).sum()),
                        ge_min_weeks=int((npres >= MIN_WEEKS).sum()), fittable=len(all_fits),
                        fittable_but_lt_min_weeks_names=sorted(names[c] for c in range(F1.shape[1]) if c not in all_fits),
                        removed_22june_artifact=sorted(names[c] for c in a9), removed_week50=sorted(names[c] for c in w50),
                        tracked=len(ft), min_weeks=MIN_WEEKS, min_flows=N_PRESENT)

# ---------------- QUIC
dates, Y, fq, stq, classes, wk, nw = H.quic_anatomy()
stq = set(stq)
gq = gate_steps({c: r for c, r in fq.items() if r['drop'] > 0.15})
out['quic'] = dict(C1=width_stats([fq[c]['trans_weeks_10_90'] for c in stq]),
                   C1_all_degraded=width_stats([fq[c]['trans_weeks_10_90'] for c in gq]),
                   C2=anat(fq, stq))
w08 = {c for c in stq if wk(c) == '2025-W08'}
out['quic']['C3'] = dict(rule='apps whose (gated) step changepoint is 2025-W08 removed from every count (p1 QUIC_wo_cluster)',
                         removed=len(w08), removed_apps=sorted(classes[c] for c in w08),
                         **anat({c: r for c, r in fq.items() if c not in w08}, stq - w08))
cq = collections.Counter(wk(c) for c in stq)
out['quic']['C6_step_weeks'] = dict(sorted(cq.items()))
degq = list(gq)
out['quic']['C4'] = dict(forward_weeks=nw, n_weeks_degraded=dict(min=int(min(fq[c]['n_weeks'] for c in degq)),
                         median=float(np.median([fq[c]['n_weeks'] for c in degq])), max=int(max(fq[c]['n_weeks'] for c in degq))))
out['quic']['C5'] = dict(apps=len(classes), tracked=len(fq))
p1 = json.load(open(f'{ROOT}/results/anatomy/paper/p1_side_by_side.json'))['QUIC_wo_cluster']['gated']['stats']
out['quic']['C3_p1_json'] = dict(degraded=p1['n_degraded'], step=p1['n_step'], share=p1['step_fraction'], lost=p1['lost_mass_share_step'])
jdump(out, f'{ROOT}/talk_assets/data/c_lookups.json')
print(json.dumps(out, indent=1, default=str))
