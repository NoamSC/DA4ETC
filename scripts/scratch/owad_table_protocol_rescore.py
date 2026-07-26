#!/usr/bin/env python
"""Re-score the ported OWAD baseline on the EXACT tab:maint protocol
(scripts/analysis/medic_fullrlls_maintenance.py, W16 regime).

Protocol (identical to the canonical maintenance JSON that produces the
table's deployed/medic/flat/retrain numbers):
  - all-180 macro-F1 via p2() (absent class -> 0)
  - on the shared vanilla embedding subsample of each week
    (results/inference_auditfix/week_16_vanilla_bs64 -> embedding_indices)
  - a buyer's purchased flows excluded from ITS OWN weekly evaluation
    (for OWAD: ~labeled_mask, its 900 flows/week)
  - whole = weeks 17..52 mean ; final quarter (FQ) = weeks 41..52 mean

OWAD's saved npz (results/inference/baseline_owad_w16) is ALREADY stored on the
vanilla subsample rows (verified: owad['embedding_indices'] == van['embedding_indices']
and owad true == van true[sub]), so no re-indexing is needed -- we just drop the
labeled_mask rows and run p2(), exactly as the frozen arms are scored but with the
buyer-exclusion rule the table applies to every method that buys labels.

Also reproduces deployed/medic/flat/retrain from the canonical json to prove the
protocol matches, so OWAD's number is apples-to-apples with the table.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
OWAD = ROOT / 'results/inference/baseline_owad_w16'
CANON = ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def owad_curve(exclude_bought=True):
    """P2 per week on the vanilla subsample, dropping OWAD's own purchased flows."""
    out, labels = {}, {}
    for w in WEEKS:
        vp = VAN / f'WEEK-2022-{w:02d}.npz'
        op = OWAD / f'WEEK-2022-{w:02d}.npz'
        if not op.exists():
            continue
        v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
        o = np.load(op)
        t, pr, mask = o['true_labels'], o['pred_labels'], o['labeled_mask'].astype(bool)
        # sanity: OWAD rows must be exactly the vanilla subsample rows
        assert len(t) == len(sub) and np.array_equal(t, t_v[sub]), f'wk{w} row misalignment'
        labels[w] = int(mask.sum())
        if exclude_bought:
            keep = ~mask
            t, pr = t[keep], pr[keep]
        out[w] = p2(t, pr)
    return out, labels


def summ(cur):
    ws = [w for w in WEEKS if w in cur]
    fq = [cur[w] for w in ws if w >= 41]
    return dict(whole=float(np.mean([cur[w] for w in ws])),
                final_quarter=float(np.mean(fq)), weeks=len(ws))


def main():
    owad, labels = owad_curve(exclude_bought=True)
    owad_incl, _ = owad_curve(exclude_bought=False)
    s = summ(owad)
    s_incl = summ(owad_incl)
    total_labels = int(sum(labels.values()))

    canon = json.load(open(CANON))['summary']

    dep = canon['deployed']; med = canon['medic']; flat = canon['flat']; ret = canon['retrain']

    print('=== canonical table protocol (medic_fullrlls_maintenance_w16.json) ===')
    for name, d in (('Untouched(deployed)', dep), ('MEDIC-narrow(medic)', med),
                    ('MEDIC-wide(flat)', flat), ('Retrain', ret)):
        print(f'  {name:22s} whole {d["whole"]:.4f}  FQ {d["final_quarter"]:.4f}')

    print('\n=== OWAD on the SAME protocol (buys excluded from own week) ===')
    print(f'  OWAD                   whole {s["whole"]:.4f}  FQ {s["final_quarter"]:.4f}  ({s["weeks"]} wks)')
    print(f'  OWAD (buys INCLUDED)   whole {s_incl["whole"]:.4f}  FQ {s_incl["final_quarter"]:.4f}   (reference only)')
    print(f'  OWAD total labels (36 wks) = {total_labels}')
    print(f'  per-week labels: min {min(labels.values())} max {max(labels.values())}  '
          f'({len(labels)} weeks buying)')

    print('\n=== verdict (FQ, table protocol) ===')
    print(f'  OWAD FQ {s["final_quarter"]:.4f}  vs  MEDIC-narrow {med["final_quarter"]:.4f}  '
          f'({s["final_quarter"]-med["final_quarter"]:+.4f})')
    print(f'  OWAD FQ {s["final_quarter"]:.4f}  vs  MEDIC-wide   {flat["final_quarter"]:.4f}  '
          f'({s["final_quarter"]-flat["final_quarter"]:+.4f})')

    out = dict(protocol='tab:maint (medic_fullrlls_maintenance_w16): all-180 macro-F1, '
                        'vanilla W16 embedding subsample, buys excluded from own week',
               owad=dict(summary=s, per_week={str(w): owad[w] for w in sorted(owad)},
                         per_week_labels={str(w): labels[w] for w in sorted(labels)},
                         total_labels=total_labels,
                         summary_buys_included=s_incl),
               canonical=dict(deployed=dep, medic=med, flat=flat, retrain=ret))
    op = ROOT / 'results/critics/owad_table_protocol.json'
    json.dump(out, open(op, 'w'), indent=2)
    print(f'\n[json] -> {op}')


if __name__ == '__main__':
    main()
