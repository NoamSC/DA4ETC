#!/usr/bin/env python
"""IMC27 STEP 2.3: the 17 Feb 2025 (QUICEXT-25, 2025-W08) event, paper table.

For every app (not only those on Google/Cloudflare, as b1_infra.py does), from the frozen
2024-W41 model and the W06-W08 test splits (b1_infra.load, imported read-only):
  - dominant DST_ASN and its share (weeks 2025-W06/W07), operator name for known ASNs
  - status: 'jumped W08' (step changepoint 2025-W08, drop > 0.15), 'degraded other', 'did not jump'
  - cause class from the QUIC taxonomy (results/anatomy/b1_quic_taxonomy.json) for step apps
  - full-handshake (no PSK ext 41) and resumed recall, Mon-Fri 10-14 Feb vs 17-21 Feb
  - server handshake flight = server->client bytes within the first 10 packets, median, full handshakes
Then: (a) the 15 W08 jumpers by ASN, (b) every app on AS15169 / AS13335 that did NOT jump,
(c) flight change summary per operator. Aggregates per app only (no client data).

Output: results/anatomy/paper/p3_feb17.json, figs/anatomy/paper/tab_feb17.{md,tex}
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_infra  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
B = f'{ROOT}/results/anatomy'
OUTJ = f'{B}/paper/p3_feb17.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_feb17'
OPS = {15169: 'Google', 396982: 'Google Cloud', 13335: 'Cloudflare', 16509: 'Amazon', 8075: 'Microsoft',
       32934: 'Meta', 54113: 'Fastly', 20940: 'Akamai', 2852: 'CESNET'}
SHRINK = 100  # bytes: a flight median change smaller than this counts as unchanged


def main():
    df, F = b1_infra.load()
    df = df[df['app'].notna() & ~df['app'].astype(str).str.contains('background')]
    tax = json.load(open(f'{B}/b1_quic_taxonomy.json'))['step']['apps']
    base = df[df['week'].isin(['2025-W06', '2025-W07'])]
    vc = base.groupby('app')['asn'].agg(lambda s: s.value_counts(normalize=True).head(2).to_dict())
    per = np.where(df['day'].between('2025-02-10', '2025-02-14'), 'pre',
                   np.where(df['day'].between('2025-02-17', '2025-02-21'), 'post', ''))
    df = df.assign(per=per)
    rows = []
    for app, top in vc.items():
        asn, share = next(iter(top.items()))
        f = F.get(app)
        if f is None:
            status = 'not eligible'
        elif f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08':
            status = 'jumped W08'
        elif f['drop'] > 0.15:
            status = f"degraded other ({f['step_week_label']}, {'step' if f['step_wins'] else 'ramp'})"
        elif f['ref'] <= 0.15:
            status = 'cannot degrade (source F1 <= 0.15)'   # review 2026-11-03: not a "did not jump" case
        else:
            status = 'did not jump'
        rec = dict(app=app, asn=int(asn), operator=OPS.get(int(asn), 'other'), asn_share=float(share),
                   second_asn={int(k): float(v) for k, v in list(top.items())[1:]},
                   status=status, cause=tax.get(app, {}).get('cls'),
                   loss_share_full=(tax.get(app, {}).get('handshake') or {}).get('loss_share_full'))
        for hs, m in (('full', ~df['psk']), ('resumed', df['psk'])):
            for p in ('pre', 'post'):
                g = df[(df['app'] == app) & m & (df['per'] == p)]
                rec[f'{hs}_{p}_n'] = int(len(g))
                rec[f'{hs}_{p}_recall'] = float(g['ok'].mean()) if len(g) else None
                rec[f'{hs}_{p}_srv_median'] = float(g['srv'].median()) if len(g) else None
        a, b = rec['full_pre_srv_median'], rec['full_post_srv_median']
        rec['full_srv_delta'] = None if a is None or b is None else b - a
        rows.append(rec)
    R = pd.DataFrame(rows)
    jump = R[R.status == 'jumped W08'].sort_values(['operator', 'cause', 'app'])
    on = R[R.asn.isin([15169, 13335]) & (R.status != 'jumped W08')].sort_values(['operator', 'app'])
    summ = {}
    for op_asn, op in ((15169, 'Google'), (13335, 'Cloudflare')):
        g = R[(R.asn == op_asn) & R.full_srv_delta.notna() & (R.full_pre_n >= 30) & (R.full_post_n >= 30)]
        below = g[g.full_pre_srv_median < 8400]  # 8,400 B = 10-packet window ceiling (7 full-size packets)
        summ[op] = dict(n_apps=int(len(g)), n_below_ceiling=int(len(below)),
                        n_shrank=int((below.full_srv_delta <= -SHRINK).sum()),
                        n_unchanged=int((below.full_srv_delta.abs() < SHRINK).sum()),
                        median_delta_below_ceiling=float(below.full_srv_delta.median()) if len(below) else None,
                        jumped_W08=int((g.status == 'jumped W08').sum()))
    res = dict(rule='flight = server->client bytes in first 10 packets, full handshakes, median Mon-Fri 10-14 vs 17-21 Feb 2025; '
                    f'|delta| < {SHRINK} B = unchanged; apps with >= 30 full-handshake flows in both periods',
               n_jumped=int(len(jump)), jumped_by_operator=jump.groupby('operator').size().to_dict(),
               jumped_by_asn=jump.groupby('asn').size().to_dict(), operator_summary=summ,
               apps=R.to_dict(orient='records'))
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    json.dump(res, open(OUTJ, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    write(jump, on, res)


def write(jump, on, res):
    fmt = lambda v, p=2: '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:,.{p}f}'  # noqa: E731

    def line(x):
        return [x.app, f'AS{x.asn} ({x.operator}, {x.asn_share:.2f})', x.status if x.status != 'jumped W08' else (x.cause or '–'),
                f'{fmt(x.full_pre_recall)} → {fmt(x.full_post_recall)}', f'{fmt(x.resumed_pre_recall)} → {fmt(x.resumed_post_recall)}',
                f'{fmt(x.full_pre_srv_median, 0)} → {fmt(x.full_post_srv_median, 0)}', fmt(x.full_srv_delta, 0)]
    head = ['app', 'dominant ASN (operator, share)', 'cause class / status', 'recall, full handshakes', 'recall, resumed',
            'server flight, full (bytes, median)', 'Δ bytes']
    md = ['# 17 Feb 2025 (QUICEXT-25 2025-W08): auto-generated by scripts/anatomy/p3_feb17.py', '', res['rule'], '',
          f"W08 jumpers: {res['n_jumped']}; by operator {res['jumped_by_operator']}; by ASN {res['jumped_by_asn']}.", '',
          'Operator summary (apps with >= 30 full-handshake flows in both periods; flights below the 8,400 B ceiling):', '']
    for op, s in res['operator_summary'].items():
        md.append(f"- {op}: {s['n_apps']} apps, {s['n_below_ceiling']} below ceiling, {s['n_shrank']} shrank by >= 100 B, "
                  f"{s['n_unchanged']} unchanged; median change {fmt(s['median_delta_below_ceiling'], 0)} B; {s['jumped_W08']} jumped in W08")
    md += ['', '## (a) The W08 jumpers', '', '| ' + ' | '.join(head) + ' |', '|---' * len(head) + '|']
    md += ['| ' + ' | '.join(line(x)) + ' |' for x in jump.itertuples()]
    md += ['', '## (b) Apps on AS15169 / AS13335 that did not jump in W08', '', '| ' + ' | '.join(head) + ' |', '|---' * len(head) + '|']
    md += ['| ' + ' | '.join(line(x)) + ' |' for x in on.itertuples()]
    open(OUTT + '.md', 'w').write('\n'.join(md) + '\n')
    tex = ['% auto-generated by scripts/anatomy/p3_feb17.py; (a) W08 jumpers', '\\begin{tabular}{llllrr}', '\\toprule',
           'app & ASN & cause & recall full (pre$\\to$post) & flight pre & flight post \\\\', '\\midrule']
    for x in jump.itertuples():
        tex.append(f'{x.app} & AS{x.asn} & {x.cause or "--"} & {fmt(x.full_pre_recall)}$\\to${fmt(x.full_post_recall)} & '
                   f'{fmt(x.full_pre_srv_median, 0)} & {fmt(x.full_post_srv_median, 0)} \\\\')
    tex += ['\\bottomrule', '\\end{tabular}']
    open(OUTT + '.tex', 'w').write('\n'.join(tex).replace(',', '{,}') + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
