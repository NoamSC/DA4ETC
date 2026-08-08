#!/usr/bin/env python
"""Build a focused 2-app PDF (GitLab + Firefox Remote Settings) from the per-app
markdown, with a short intro that frames mechanistic COHERENCE (not mere timing)
as the causality bar. Reuses CSS / link_callback / md->pdf from build_pdf.py.

  .../envs/ml2/bin/python docs/drift_case_studies/build_two_apps.py
"""
import os

# importing build_pdf applies its hashlib md5 shim and gives us CSS/link_callback
import build_pdf as B
import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'CASE_STUDIES_gitlab_firefox.pdf')

INTRO = """# Two Discrete-Drift Case Studies: GitLab and Firefox Remote Settings

*CESNET-TLS-Year22, frozen Week-16 source model. Companion evidence for "The Illusion of
Continuous Drift."*

Both classes show a permanent, single-week collapse of the frozen classifier. We put each through a
**measurement-side audit** - accounting for the exporter's PPI semantics (payload bytes only,
zero-payload packets dropped) and stratifying by client fingerprint (JA3), endpoint ASN, IP version,
and source IP - to separate a real external *server* event from a *client-population* (composition)
artifact. The audit splits the two cases apart:

- **Firefox = server-side, and it survives every test.** A dated endpoint migration (Firefox Remote
  Settings, Amazon AWS -> Shared Services Canada) enlarges the server->client download. A **paired-IP**
  test (the *same* source IPs on both endpoints in one week) shows they get a ~3.9x larger download
  tail from the new endpoint, and a boundary placebo sweep makes firefox the 99th-percentile outlier -
  a genuine per-class server change, tied to a documented Mozilla migration.
- **GitLab = cause unresolved (cautionary).** The apparent "server sent a 1,200 B response" was a PPI
  slot-shift artifact (zero-payload packets are dropped). Three things then change at once at w35 -
  the server handshake flight grows for most fixed client fingerprints (5/7 JA3s), the client
  population turns over almost entirely (incl. the sole IPv6 automation host leaving), and the model
  fails on *every* post-w35 flow regardless of flight mode - so no single cause is isolable and the
  discriminative feature is unidentified. The coincident GitLab security patch is neither confirmed
  nor excluded. Both the earlier "server upgrade" and the intermediate "pure client turnover" readings
  were overclaims.

The contrast is the lesson: timing coincidence is not causality. The same audit *confirms* one case
(firefox, a real external server event) and finds the other (gitlab) genuinely *unresolved* - that
discriminating power, and the discipline to report an unresolved result rather than a tidy story, is
the point.

---

"""


def load(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return f.read()


def main():
    gitlab = load('01_gitlab.md').replace(
        '## Rank 1 - gitlab', '## GitLab  (`gitlab.fit.cvut.cz`)')
    firefox = load('02_firefox-settings.md').replace(
        '## Rank 2 - firefox-settings', '## Firefox Remote Settings  (`firefox.settings.services.mozilla.com`)')
    text = INTRO + gitlab + '\n\n---\n\n' + firefox
    body = markdown.markdown(
        text, extensions=['tables', 'fenced_code', 'sane_lists', 'nl2br'])
    html = f"<html><head><meta charset='utf-8'><style>{B.CSS}</style></head>" \
           f"<body>{body}</body></html>"
    with open(OUT, 'wb') as out:
        res = pisa.CreatePDF(html, dest=out, link_callback=B.link_callback,
                             encoding='utf-8')
    if res.err:
        raise SystemExit(f'FAILED with {res.err} errors')
    print('wrote', OUT, f'({os.path.getsize(OUT)//1024} KB)')


if __name__ == '__main__':
    main()
