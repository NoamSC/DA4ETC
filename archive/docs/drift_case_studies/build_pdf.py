#!/usr/bin/env python
"""Build DRIFT_CASE_STUDIES.pdf from DRIFT_CASE_STUDIES.md.

markdown -> HTML (tables/fenced code) -> xhtml2pdf (pisa), matching the original
PDF's producer. Relative image paths (./foo.png) resolve against this directory.

Run with the ml2 env python from the repo root or this dir:
  .../envs/ml2/bin/python docs/drift_case_studies/build_pdf.py
"""
import os
import sys

# reportlab (pulled in by xhtml2pdf) calls md5(usedforsecurity=False), which
# Python 3.8's hashlib.md5 rejects. Shim it before importing xhtml2pdf.
import hashlib as _hashlib
_orig_md5 = _hashlib.md5
def _md5(*a, **k):
    k.pop('usedforsecurity', None)
    return _orig_md5(*a, **k)
_hashlib.md5 = _md5

import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'DRIFT_CASE_STUDIES.md')
OUT = os.path.join(HERE, 'DRIFT_CASE_STUDIES.pdf')

CSS = """
@page { size: A4; margin: 1.6cm 1.4cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 8.5pt; line-height: 1.35; color: #111; }
h1 { font-size: 16pt; margin: 0 0 6pt 0; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt 0; border-bottom: 1px solid #444; padding-bottom: 2px; }
h3 { font-size: 10.5pt; margin: 9pt 0 3pt 0; color: #222; }
p, li { font-size: 8.5pt; }
code { font-family: Courier, monospace; font-size: 8pt; background: #f2f2f2; }
em { color: #333; }
table { border-collapse: collapse; margin: 5pt 0; width: 100%; }
th, td { border: 0.5pt solid #999; padding: 2.5pt 4pt; font-size: 7.6pt; text-align: left;
         vertical-align: top; }
th { background: #eaeaea; font-weight: bold; }
img { max-width: 100%; }
hr { border: 0; border-top: 1px solid #bbb; margin: 10pt 0; }
"""


def link_callback(uri, rel):
    """Resolve relative resource paths (images) to absolute filesystem paths."""
    if uri.startswith('http://') or uri.startswith('https://'):
        return uri
    path = os.path.normpath(os.path.join(HERE, uri.lstrip('./')))
    return path if os.path.exists(path) else uri


def main():
    with open(SRC, encoding='utf-8') as f:
        text = f.read()
    body = markdown.markdown(
        text, extensions=['tables', 'fenced_code', 'sane_lists', 'nl2br'])
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head>" \
           f"<body>{body}</body></html>"
    with open(OUT, 'wb') as out:
        result = pisa.CreatePDF(html, dest=out, link_callback=link_callback,
                                encoding='utf-8')
    if result.err:
        print(f'FAILED with {result.err} errors', file=sys.stderr)
        sys.exit(1)
    print('wrote', OUT, f'({os.path.getsize(OUT)//1024} KB)')


if __name__ == '__main__':
    main()
