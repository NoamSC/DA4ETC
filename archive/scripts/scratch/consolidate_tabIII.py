#!/usr/bin/env python
"""Consolidate every tab:maint (Table III) row's whole-year / final-quarter macro-F1
+ gap-closed on the NEW backbone. Robust to missing series (no crash). Writes
results/critics_repro/tabIII_consolidated.json.  Gap-closed uses the REAL new-backbone
weekly-retrain oracle (diagonal); if absent, marks gap-closed as null.
"""
import json, os
import numpy as np
ROOT = '/home/anatbr/students/noamshakedc/da4etc'
N = 180

def curve_dir(d):
    out = {}
    for w in range(17, 53):
        p = f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'
        if not os.path.exists(p):
            continue
        z = np.load(p); t, pr = z['true_labels'], z['pred_labels']
        f1 = np.zeros(N)
        for c in range(N):
            tp = np.sum((t == c) & (pr == c)); fp = np.sum((t != c) & (pr == c)); fn = np.sum((t == c) & (pr != c))
            dd = 2 * tp + fp + fn; f1[c] = 2 * tp / dd if dd > 0 else 0.0
        out[w] = float(f1.mean())
    return out

def wyfq(c):
    ws = sorted(c)
    if not ws:
        return None, None
    return float(np.mean([c[w] for w in ws])), float(np.mean([c[w] for w in ws if w >= 41]))

rows = {}
try:
    pw = json.load(open(f'{ROOT}/results/critics/medic_fullrlls_maintenance_w16_repro.json'))['per_week']
    for k, lab in [('deployed', 'Static'), ('medic', 'MEDIC-narrow'), ('flat', 'MEDIC-wide'),
                   ('retrain', 'Retrain-weekly(json)')]:
        rows[lab] = wyfq({int(w): v for w, v in pw[k].items()})
except Exception as e:
    print('medic json read error', e)

for d, lab in [('results/inference_repro/weekly_retrain_diagonal', 'Retrain-weekly(diag)'),
               ('results/inference_repro/dann_fwd_w16_diagonal', 'DANN'),
               ('results/inference_repro/week_16_cotta', 'CoTTA'),
               ('results/inference_repro/week_16_tent', 'TENT'),
               ('results/inference_repro/week_16_bnstats', 'AdaBN'),
               ('results/inference_repro/baseline_netttt_st_w16', 'Self-training'),
               ('results/inference_repro/baseline_droidevolver_w16', 'DroidEvolver++'),
               ('results/inference_repro/baseline_unialign_w16', 'UniAlign'),
               ('results/inference_repro/proteus_w16', 'Proteus')]:
    c = curve_dir(d)
    if c:
        rows[lab] = wyfq(c)

for jf, lab in [('results/critics_repro/prototype_fewshot_maintenance_w16_repro.json', 'Prototype(we tried)'),
                ('results/critics_repro/openset_triggered_maintenance_w16_repro.json', 'Open-set(we tried)')]:
    try:
        j = json.load(open(f'{ROOT}/{jf}')); rows[lab] = (j.get('whole'), j.get('final_quarter'))
    except Exception:
        pass

dep = rows.get('Static')
orc = rows.get('Retrain-weekly(diag)') or rows.get('Retrain-weekly(json)')
print("\n=== tab:maint (NEW backbone) whole-year / final-quarter macro-F1 ===")
oracle_kind = 'diag(new)' if rows.get('Retrain-weekly(diag)') else 'JSON(possibly stale)'
print(f"(gap-closed vs oracle = {oracle_kind})")
out = {}
for lab, (wy, fq) in rows.items():
    gc = None
    if dep and orc and None not in (fq, dep[1], orc[1]) and (orc[1] - dep[1]):
        gc = round(100 * (fq - dep[1]) / (orc[1] - dep[1]), 1)
    out[lab] = {'whole': wy, 'fq': fq, 'gap_closed_fq_pct': gc}
    s_wy = f'{wy:.3f}' if wy is not None else '  -  '
    s_fq = f'{fq:.3f}' if fq is not None else '  -  '
    s_gc = f'{gc:+.0f}%' if gc is not None else ' n/a'
    print(f"  {lab:22s} wy={s_wy} fq={s_fq}  gapFQ={s_gc}")
json.dump({'rows': out, 'oracle_kind': oracle_kind}, open(f'{ROOT}/results/critics_repro/tabIII_consolidated.json', 'w'), indent=1)
print("-> results/critics_repro/tabIII_consolidated.json")
