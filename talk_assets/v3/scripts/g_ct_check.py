#!/usr/bin/env python
"""Talk v3 item G: Certificate Transparency (crt.sh) issuance of Google's certificates around 17 Feb 2025.

Input: crt.sh JSON per identity (https://crt.sh/?q=<identity>&output=json, downloaded 25 Nov 2026 into
talk_assets/v3/data/g_ct_download/; *.googleapis.com could not be downloaded: crt.sh answered 502/504 three times).
Per identity: certificates whose names include the identity exactly (crt.sh's search also returns lookalikes such as
'www.google.com--com.com'), deduplicated by serial number (crt.sh lists the precertificate and the certificate), not_before
between 2024-11-01 and 2025-05-31, counted per ISO week and issuing intermediate. Google Trust Services intermediates:
WR* = RSA, WE* = ECDSA (the issuer name gives the chain's intermediate and key type; CT does NOT record which chain a server
sends, nor when a certificate is deployed).
Output: talk_assets/v3/data/g_ct_check.json, g_ct_issuers_by_week.csv
Run (repo root): python -I talk_assets/v3/scripts/g_ct_check.py talk_assets/v3/data/g_ct_download
"""
import collections
import datetime as dt
import json
import os
import sys

src = sys.argv[1]
OUT = '/home/anatbr/students/noamshakedc/da4etc/talk_assets/v3/data'
lo, hi = dt.datetime(2024, 11, 1), dt.datetime(2025, 5, 31)
res, rows = {}, []
for f in sorted(os.listdir(src)):
    ident = f[:-5].replace('star.', '*.')
    try:
        d = json.load(open(f'{src}/{f}'))
    except Exception:
        res[ident] = dict(error='not downloaded (crt.sh 502/504)')
        continue
    seen = {}
    for c in d:
        nb = dt.datetime.fromisoformat(c['not_before'])
        if lo <= nb <= hi and ident in c['name_value'].split('\n'):   # exact name only (crt.sh also matches lookalikes)
            seen.setdefault(c['serial_number'], (nb, c['issuer_name'].split('CN=')[-1], c['common_name']))
    wk = collections.Counter()
    for nb, iss, cn in seen.values():
        y, w, _ = nb.isocalendar()
        wk[(f'{y}-W{w:02d}', iss)] += 1
        rows.append((ident, f'{y}-W{w:02d}', iss, cn, nb.isoformat()))
    issuers = sorted({i for _, i in wk})
    first_last = {i: (min(nb for nb, s, _ in seen.values() if s == i).isoformat(),
                      max(nb for nb, s, _ in seen.values() if s == i).isoformat()) for i in issuers}
    near = sorted((nb.isoformat(), iss, cn) for nb, iss, cn in seen.values()
                  if dt.datetime(2025, 2, 3) <= nb <= dt.datetime(2025, 2, 24))
    span = sorted(c['not_before'] for c in d)
    res[ident] = dict(n_records_downloaded=len(d), downloaded_not_before_range=[span[0], span[-1]] if span else None,
                      n_certs=len(seen), issuers=issuers, first_last_not_before=first_last,
                      per_week={f'{w}|{i}': n for (w, i), n in sorted(wk.items())}, issued_3_24_feb_2025=near[:60],
                      crt_sh=f"https://crt.sh/?q={ident.replace('*', '%25')}")
json.dump(res, open(f'{OUT}/g_ct_check.json', 'w'), indent=1)
with open(f'{OUT}/g_ct_issuers_by_week.csv', 'w') as fh:
    fh.write('identity,iso_week,issuer,common_name,not_before\n')
    for r in sorted(rows):
        fh.write(','.join(r) + '\n')
for k, v in res.items():
    print(k, {a: v[a] for a in ('n_certs', 'issuers', 'first_last_not_before') if a in v} or v)
