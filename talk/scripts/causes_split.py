"""Where the F1 lost in steps comes from, as two exact partitions (frame 18; replaces the paper's cause classes on the slide).

Reads the per-app metrics the paper's taxonomy already stores (no refit): results/anatomy/a2_taxonomy.json (TLS, week-16 model,
83 step apps) and results/anatomy/b1_quic_taxonomy.json (QUIC, 2024-W41 model, 28 step apps). Windows: 3 weeks before vs. the
step week + 2. Weight of an app = its fitted step drop (as the paper's "share of the F1 lost in steps").

Partition 1, own change vs. collateral: each app's window F1 drop = recall part + precision part (Shapley split over R and P,
exact). Recall part = its own flows are no longer recognized ("the app changed"); precision part = other apps' flows are now
called this app ("collateral").
Partition 2, client x host, of the recall part: each post-step flow of the app is "new client" if its TLS fingerprint (TLS: JA3;
QUIC: sorted TLS-extension list) is >= 3x more common among the app's flows after the step than before (base share >= 0.2%),
and "new host" if its server AS (DST_ASN) is. The recall drop splits exactly over the four groups:
sum_g share_g * (recall_before - recall_g) = recall_before - recall_after.
Apps with < 100 flows in either window: "too few flows". No clipping: parts are signed (a few apps gain recall and lose precision).

Rows: TLS = all 83 step apps; TLS_wo = without the measurement-artifact steps (22 June exposed apps, weeks 25-26; the week-50
switch apps), 62 apps, the deck's TLS numbers; QUIC = 28 apps.
Output: talk/data/causes_split.json. Run (repo root): python talk/scripts/causes_split.py
"""
import json
import sys

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from anat_common import exposed_apps, W50_MECH  # noqa: E402

B = f'{ROOT}/results/anatomy'
CELLS = {'U': 'same client, same host', 'C': 'new client, same host', 'E': 'same client, new host', 'B': 'new client, new host'}


def split(apps):
    tot = sum(a['drop'] for a in apps.values())
    agg = dict.fromkeys(list(CELLS) + ['collateral', 'too_few_flows'], 0.0)
    n_few = 0
    for a in apps.values():
        d = a['drop']
        if a.get('insufficient') or a.get('prec_share') is None:
            agg['too_few_flows'] += d
            n_few += 1
            continue
        ps, lr = a['prec_share'], a['L_R']
        agg['collateral'] += d * ps
        if abs(lr) < 1e-9:                      # no recall change: the whole drop is precision
            agg['collateral'] += d * (1 - ps)
            continue
        for c in CELLS:
            agg[c] += d * (1 - ps) * a['contrib'][c] / lr
    own = sum(agg[c] for c in CELLS)
    assert abs(own + agg['collateral'] + agg['too_few_flows'] - tot) < 1e-9
    return dict(n_apps=len(apps), n_too_few_flows=n_few, total_drop=tot,
                share_of_all={k: v / tot for k, v in agg.items()}, own_change=own / tot,
                share_of_own={CELLS[c]: agg[c] / own for c in CELLS})


tls = json.load(open(f'{B}/a2_taxonomy.json'))['main']['step']['apps']
q = json.load(open(f'{B}/b1_quic_taxonomy.json'))['step']['apps']
fq = json.load(open(f'{B}/b1_quic_anatomy.json'))['fits']            # as p2: 'insufficient' records carry no drop
q = {k: (v if 'drop' in v else dict(v, drop=fq[k]['drop'])) for k, v in q.items()}
ex = exposed_apps()
wo = {k: v for k, v in tls.items() if not (v['t'] in (25, 26) and int(k) in ex) and not (v['t'] == 50 and v['app'] in W50_MECH)}
res = dict(TLS=split(tls), TLS_wo=split(wo), QUIC=split(q))
# same app sets and weights as the paper's Fig. causes (p2 TLS / p25 A9_w50mech / p2 QUIC)
p2 = json.load(open(f'{B}/paper/p2_taxonomy.json'))
p25 = json.load(open(f'{B}/paper/p25_w50_anatomy.json'))['p2']['A9_w50mech']
for k, ref in (('TLS', p2['TLS']), ('TLS_wo', p25), ('QUIC', p2['QUIC'])):
    assert res[k]['n_apps'] == ref['n_apps'] and abs(res[k]['total_drop'] - ref['total_drop']) < 1e-9, k
json.dump(res, open(f'{ROOT}/talk/data/causes_split.json', 'w'), indent=1)
for k, r in res.items():
    print(k, r['n_apps'], 'own %.3f' % r['own_change'], {c: round(v, 3) for c, v in r['share_of_all'].items()},
          {c: round(v, 3) for c, v in r['share_of_own'].items()})
