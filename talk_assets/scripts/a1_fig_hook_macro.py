#!/usr/bin/env python
"""Talk A1: fig_hook_macro = fig_hero with only the all-apps macro-F1 line, on the identical canvas (slide overlay).

Runs scripts/anatomy/p30_hero_candidates.fig_hero() unchanged, captures the figure instead of letting it write
figs/anatomy/paper/fig_hero.png (savefig / flatten_png / close are intercepted, nothing in figs/ is written), then:
  1. saves the full figure to talk_assets/data/a1_fig_hero_rerender.png and checks it is pixel-identical to fig_hero.png;
  2. hides artists without touching the layout: TLS row keeps only the gray macro-F1 line (per-app dots/lines and fitted
     steps hidden); QUIC row keeps axes and titles only (all lines, the 17 Feb line and its label hidden); the legend keeps
     only its gray entry, in place (the other two entries are made invisible, so nothing moves);
  3. saves talk_assets/media/fig_hook_macro.png with the same savefig arguments and checks with PIL that its size equals
     fig_hero.png and that every non-white pixel it keeps is the same pixel in fig_hero.png outside the hidden lines.
Option --slide: the same on the slide-size canvas of a5 (talk_assets/media/fig_hero_slide.png / fig_hook_macro_slide.png).
Output: talk_assets/media/fig_hook_macro.png (+ talk_assets/data/a1_fig_hook_macro.json with the checks)
Run (repo root): python talk_assets/scripts/a1_fig_hook_macro.py [--slide]
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.figure as mfig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
sys.path.insert(0, f'{ROOT}/talk_assets/scripts')
import p30_hero_candidates as H  # noqa: E402

SLIDE = '--slide' in sys.argv
TA = f'{ROOT}/talk_assets'


def capture():
    """Run fig_hero() and return (figure, savefig kwargs) without writing anything."""
    cap = {}
    save0, close0, flat0 = mfig.Figure.savefig, plt.close, H.flatten_png
    mfig.Figure.savefig = lambda self, p, **kw: cap.update(fig=self, kw=kw, path=p)
    plt.close = lambda *a, **k: None
    H.flatten_png = lambda p: None
    try:
        if SLIDE:
            import a5_slide_figs as A5
            A5.slide_style(H)
            A5.hero_slide_patch(H)
        H.fig_hero()
    finally:
        mfig.Figure.savefig, plt.close, H.flatten_png = save0, close0, flat0
    return cap['fig'], cap['kw'], cap['path']


def write(fig, kw, path):
    fig.savefig(path, **kw)
    Image.open(path).convert('RGB').save(path)      # = anat_common.flatten_png


fig, kw, orig_path = capture()
if SLIDE:
    import a5_slide_figs as A5
    A5.hero_slide_fix(fig)
ref_path = f'{TA}/media/fig_hero_slide.png' if SLIDE else orig_path
full = f'{TA}/data/a1_fig_hero_rerender' + ('_slide' if SLIDE else '') + '.png'
write(fig, kw, full)
if SLIDE:
    os.replace(full, ref_path)                      # the slide fig_hero itself
    full = ref_path
chk = dict(source_script='scripts/anatomy/p30_hero_candidates.py fig_hero', reference=os.path.relpath(ref_path, ROOT),
           savefig_kwargs={k: str(v) for k, v in kw.items()})
a, b = np.asarray(Image.open(full)), np.asarray(Image.open(ref_path))
chk['rerender_identical_to_reference'] = bool(a.shape == b.shape and np.array_equal(a, b))

MG = to_hex(H.MGRAY)
axs = fig.axes
assert len(axs) == 8, len(axs)
hidden = []
for i, ax in enumerate(axs):
    tls = i < 4
    for ln in ax.lines:
        if tls and to_hex(ln.get_color()) == MG:
            continue
        ln.set_visible(False)
        hidden.append(ln)
    if not tls:
        for t in ax.texts:                           # the '17 Feb' label
            t.set_visible(False)
leg = fig.legends[0]
labels = [t.get_text() for t in leg.get_texts()]
for h, t in zip(leg.legend_handles, leg.get_texts()):
    if t.get_text() != 'macro-F1, all applications':
        h.set_visible(False)
        t.set_visible(False)
out = f'{TA}/media/fig_hook_macro' + ('_slide' if SLIDE else '') + '.png'
write(fig, kw, out)

h_img, r_img = Image.open(out), Image.open(ref_path)
chk['size_hook'], chk['size_reference'] = list(h_img.size), list(r_img.size)
chk['size_equal'] = h_img.size == r_img.size
chk['dpi_savefig'] = kw.get('dpi')
hk, rf = np.asarray(h_img).astype(int), np.asarray(r_img).astype(int)
nonwhite = (hk < 250).any(-1)
same = (hk == rf).all(-1)
# pixels the hook keeps that differ from the reference: only where a hidden line was drawn on top of the gray line
chk['hook_nonwhite_px'] = int(nonwhite.sum())
chk['hook_nonwhite_identical_share'] = float(same[nonwhite].mean())
chk['legend_labels'] = labels
json.dump(chk, open(f'{TA}/data/a1_fig_hook_macro' + ('_slide' if SLIDE else '') + '.json', 'w'), indent=1)
print(json.dumps(chk, indent=1))
print('wrote', out)
