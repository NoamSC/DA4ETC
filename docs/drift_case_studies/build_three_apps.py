#!/usr/bin/env python
"""Build a focused 3-case PDF (Firefox Remote Settings, Xiaomi MiStat, Docker
registry) - the externally-grounded discrete-drift cases, each hardened through
three rounds of adversarial critique. Reuses CSS/link_callback from build_pdf.py.

  .../envs/ml2/bin/python docs/drift_case_studies/build_three_apps.py
"""
import os
import build_pdf as B          # applies hashlib md5 shim; gives CSS + link_callback
import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'CASE_STUDIES_three_validated.pdf')

INTRO = """# Three Externally-Grounded Discrete-Drift Case Studies

*CESNET-TLS-Year22, frozen Week-16 source model. Companion evidence for "The Illusion of
Continuous Drift."*

Each of these application classes shows a permanent, single-week collapse of the frozen classifier
tied to a real change in the service, not a dataset artifact. Each was put through the same
measurement-side audit - accounting for the exporter's PPI semantics (payload bytes only,
zero-payload packets dropped) and stratifying by client fingerprint (JA3), endpoint ASN, IP version,
and source IP, with paired-IP / within-fingerprint controls and a boundary placebo sweep - and then
through **three rounds of adversarial critique and correction**. The audit separates a genuine
server-side change from a client-population artifact: the same machinery that reduced the companion
gitlab case to "cause unresolved."

- **firefox-settings - server endpoint migration (cleanest).** Firefox Remote Settings moved off
  Amazon AWS onto Shared Services Canada. A paired-IP test (the same source IPs on both endpoints in
  one week) shows the download tail roughly quadruples on the new endpoint; a placebo sweep makes it
  a 99th-percentile per-class outlier. Dated by a Mozilla infrastructure move plus Bugzilla 1795710.
- **xiaomi-tracking - CDN migration + client co-shift (mixed, honest).** `data.mistat.intl.xiaomi.com`
  moved Azure -> Akamai. Holding the client fingerprint fixed, the CDN returns larger responses
  (4,189 -> ~6,400 B) - a real server-side change - but a new client TLS fingerprint arrives
  alongside, so it is a mixed server+client co-shift, not pure server-side. The CDN change is
  externally verifiable (public ASN ownership) but undated.
- **docker-registry - server-side auth-flow restructuring (clean, distinct mechanism).** Docker
  folded the bearer-token round-trip off the sibling host `auth.docker.io` - a whole class that
  drains 9,675 -> 73 flows the same week - onto the registry session; the +5 folded packets survive
  within-fingerprint and paired-IP controls. Strong in-data; external undated.

Two are clean server-side changes (firefox, docker); one is an honest mixed case (xiaomi). Together
they show the audit can both confirm a real external cause and bound its mechanism - and, in the
gitlab companion, decline to name one when the data does not support it.

---

"""


def load(name, old_h, new_h):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return f.read().replace(old_h, new_h, 1)


def main():
    ff = load('02_firefox-settings.md', '## Rank 2 - firefox-settings',
              '## Firefox Remote Settings  (`firefox.settings.services.mozilla.com`)')
    xi = load('04_xiaomi-tracking.md', '## Rank 4 - xiaomi-tracking',
              '## Xiaomi MiStat telemetry  (`data.mistat.intl.xiaomi.com`)')
    dk = load('03_docker-registry.md', '## Rank 3 - docker-registry',
              '## Docker registry  (`registry-1.docker.io`)')
    text = INTRO + ff + '\n\n---\n\n' + xi + '\n\n---\n\n' + dk
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists', 'nl2br'])
    html = f"<html><head><meta charset='utf-8'><style>{B.CSS}</style></head><body>{body}</body></html>"
    with open(OUT, 'wb') as out:
        res = pisa.CreatePDF(html, dest=out, link_callback=B.link_callback, encoding='utf-8')
    if res.err:
        raise SystemExit(f'FAILED with {res.err} errors')
    print('wrote', OUT, f'({os.path.getsize(OUT)//1024} KB)')


if __name__ == '__main__':
    main()
