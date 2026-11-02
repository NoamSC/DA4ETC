#!/usr/bin/env python
"""Which QUIC_SNI values cause the remaining label mismatches (servicemap engine, bare=1,
vs official datazoo labels in the L file)? Same ~24 sampled days as --validate.
Output: /home/anatbr/dataset/CESNET-QUICEXT-25/labels_mismatch_snis.json (domains only)."""
import json
import sys

import pandas as pd
import tables

sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc/scripts/anatomy')
import b1_label_weeks as B  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
enum = json.load(open(f'{ROOT}/results/anatomy/quic/datazoo_app_enum.json'))
L = B.Labeler(1)
rows = []
with tables.open_file(B.H5) as db:
    tabs = list(db.get_node('/flows'))
    print('n tables', len(tabs), 'columns', tabs[0].colnames[:60], flush=True)
    for t in tabs[::max(1, len(tabs) // 24)]:
        d = t.read(0, min(t.nrows, 200000))
        sni = [x.decode() if isinstance(x, bytes) else str(x) for x in d['QUIC_SNI']]
        rows.append(pd.DataFrame({'sni': sni, 'app': [enum[str(int(a))] for a in d['APP']]}))
df = pd.concat(rows)
df['pred'] = df['sni'].map(L)
bad = df[df['pred'] != df['app']]
out = {}
for (a, p), g in bad.groupby(['app', 'pred']):
    vc = g['sni'].value_counts()
    out[f'{a} -> {p}'] = dict(n=int(len(g)), n_snis=int(len(vc)), top=vc.head(12).to_dict())
# ambiguity check: same SNI with several official apps?
amb = df.groupby('sni')['app'].nunique()
out['_snis_with_multiple_official_apps'] = int((amb > 1).sum())
out['_flows_on_ambiguous_snis'] = int(df['sni'].isin(amb[amb > 1].index).sum())
ex = df[df['sni'].isin(amb[amb > 1].index)].groupby(['sni', 'app']).size().sort_values(ascending=False).head(20)
out['_ambiguous_examples'] = {f'{s} | {a}': int(c) for (s, a), c in ex.items()}
json.dump(out, open(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_mismatch_snis.json', 'w'), indent=1)
for k, v in sorted(out.items(), key=lambda kv: -kv[1]['n'] if isinstance(kv[1], dict) and 'n' in kv[1] else 0)[:10]:
    print(k, v if not isinstance(v, dict) else {'n': v.get('n'), 'n_snis': v.get('n_snis'), 'top': dict(list(v.get('top', {}).items())[:6])}, flush=True)
print('ambiguous SNIs', out['_snis_with_multiple_official_apps'], 'flows', out['_flows_on_ambiguous_snis'])
