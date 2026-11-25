#!/usr/bin/env python
"""Talk A5: slide-size re-exports (~5.5 x 3.1 in, text 11 pt, 300 dpi, the paper's colors) of fig_maintenance, fig_stepmap,
fig_decomp, fig_repair and fig_causes, by running the paper's own plotting functions (scripts/anatomy/p10_report_figs.py)
unchanged with three overrides: (1) every plt.subplots call gets figsize (5.5, 3.1); (2) every font size = 11 pt (rcParams and
the module's FS); (3) Figure.savefig is intercepted: the figure is re-laid out so the axes clear the figure legends and written
to talk_assets/media/<name>_slide.png instead of figs/anatomy/paper/ (flatten_png and every write under results/ are redirected,
so no paper figure or result file is touched). Per-figure legend columns / anchors (LEGEND) only where 11 pt text would not fit.
fig_hero_slide / fig_hook_macro_slide: python talk_assets/scripts/a1_fig_hook_macro.py --slide (uses slide_style,
hero_slide_patch and hero_slide_fix below on p30_hero_candidates.fig_hero; one canvas for both, 5.5 x 4.5 in: the 2 x 4 grid
with 11 pt text does not fit in 3.1 in). fig_repair_slide is 5.5 x 3.6 in (SIZE).
Output: talk_assets/media/fig_{maintenance,stepmap,decomp,repair,causes}_slide.png
Run (repo root): python talk_assets/scripts/a5_slide_figs.py [maintenance stepmap decomp repair causes]
"""
import builtins
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.figure as mfig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
TA = f'{ROOT}/talk_assets'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
W_IN, H_IN, FS = 5.5, 3.1, 11
# per-figure legend overrides {function: {legend index: kwargs}} (11 pt text on a 5.5 in canvas)
# ('_wrap': labels longer than this break after their first ', ' -- same words, two lines)
LEGEND = {'maintenance': {0: dict(ncol=3, handlelength=1.4, handletextpad=0.4, columnspacing=0.8, _wrap=22)},
          'decomp': {0: dict(ncol=2)},
          'repair': {0: dict(bbox_to_anchor=(0.0, 0.995)), 1: dict(bbox_to_anchor=(0.50, 0.82)),
                     2: dict(bbox_to_anchor=(0.50, 0.995))}}


def _two_line_dates(fig):
    import matplotlib.dates as mdates
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))


POST = {'decomp': _two_line_dates}     # per-figure fixes applied before saving
SIZE = {'repair': (W_IN, 3.6)}         # three legend blocks + in-panel reference labels need the extra height


def slide_style(mod):
    mod.FS = FS
    plt.rcParams.update({k: FS for k in ('font.size', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize',
                                         'legend.fontsize', 'axes.titlesize', 'legend.title_fontsize')})


def _flatten(p):
    Image.open(p).convert('RGB').save(p)


def fit_legends(fig, tight=True):
    """Re-run tight_layout with the figure legends kept clear (top legends above the axes, bottom legends below)."""
    if not tight:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    top, bot = 1.0, 0.0
    for lg in fig.legends:
        bb = lg.get_window_extent(r).transformed(fig.transFigure.inverted())
        if (bb.y0 + bb.y1) / 2 > 0.5:
            top = min(top, bb.y0 - 0.01)
        else:
            bot = max(bot, bb.y1 + 0.01)
        if bb.x0 < -0.005 or bb.x1 > 1.005:
            print(f'  WARNING legend wider than the canvas: x {bb.x0:.2f}..{bb.x1:.2f}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig.tight_layout(rect=(0, bot, 1, top))


def run_p10(name):
    import p10_report_figs as P
    slide_style(P)
    written = []
    save0, sub0, leg0 = mfig.Figure.savefig, plt.subplots, mfig.Figure.legend
    nleg = {'n': 0}
    redirect = f'{TA}/data/a5_redirected_writes'
    os.makedirs(redirect, exist_ok=True)

    def subplots(*a, **k):
        k['figsize'] = SIZE.get(name, (W_IN, H_IN))
        return sub0(*a, **k)

    def legend(self, *a, **k):
        o = dict(LEGEND.get(name, {}).get(nleg['n'], {}))
        wrap = o.pop('_wrap', None)
        k.update(o)
        nleg['n'] += 1
        if wrap and len(a) >= 2:
            a = (a[0], [x.replace(', ', ',\n', 1) if len(x) > wrap else x for x in a[1]]) + tuple(a[2:])
        return leg0(self, *a, **k)

    def savefig(self, path, **kw):
        stem = os.path.basename(str(path))[:-4]
        out = f'{TA}/media/{stem}_slide.png'
        if name in POST:
            POST[name](self)
        has_cbar = any(getattr(ax, '_colorbar', None) is not None for ax in self.axes) or name == 'stepmap'
        fit_legends(self, tight=not has_cbar)
        save0(self, out, dpi=300, bbox_inches='tight' if has_cbar else None, pad_inches=0.04)
        _flatten(out)
        written.append(out)

    def safe_open(f, mode='r', *a, **k):
        if any(c in mode for c in 'wax+') and str(f).startswith(f'{ROOT}/results'):
            f = f'{redirect}/{os.path.basename(str(f))}'
        return builtins.open(f, mode, *a, **k)

    plt.subplots, mfig.Figure.savefig, mfig.Figure.legend = subplots, savefig, legend
    P.flatten_png, P.open = (lambda p: None), safe_open
    try:
        getattr(P, name)()
    finally:
        plt.subplots, mfig.Figure.savefig, mfig.Figure.legend = sub0, save0, leg0
    for o in written:
        print('wrote', os.path.relpath(o, ROOT), Image.open(o).size)
    return written


# ---------------------------------------------------------------- fig_hero on the slide canvas (used by a1 --slide)
# 2 x 4 panels with 11 pt text need more than 3.1 in: legend (2 rows), dataset name, two-line panel titles, ticks and axis title
# per row; heights in inches -> figure fractions
HERO_H = 4.5
HERO_ADJ = dict(left=0.105, right=0.985, top=1 - 1.2 / HERO_H, bottom=0.52 / HERO_H, hspace=2.0, wspace=0.12)


def hero_slide_patch(H):
    """fig_hero(): slide canvas 5.5 x 4.5 in with margins for 11 pt text; legend in two columns (one row of three entries
    would be wider than the canvas)."""
    sub0, leg0 = plt.subplots, mfig.Figure.legend

    def subplots(*a, **k):
        k['figsize'] = (W_IN, HERO_H)
        fig, axs = sub0(*a, **k)
        adj0 = fig.subplots_adjust
        fig.subplots_adjust = lambda **kw: adj0(**HERO_ADJ)
        return fig, axs

    def legend(self, *a, **k):
        k.update(ncol=2, columnspacing=0.8, handlelength=1.5)
        return leg0(self, *a, **k)
    H.plt.subplots = subplots
    mfig.Figure.legend = legend


def hero_slide_fix(fig):
    """After fig_hero(): break panel titles wider than their panel at the first hyphen (same text, two lines), and put each
    dataset name 0.5 in above its row (fig_hero's fixed offset was tuned for one-line 9 pt titles)."""
    axs = fig.axes
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in axs:
        t = ax._left_title
        if t.get_window_extent(r).width > ax.get_window_extent(r).width * 1.08 and '-' in t.get_text():
            s = t.get_text()
            i = s.index('-') + 1
            t.set_text(s[:i] + '\n' + s[i:])
    h_in = fig.get_size_inches()[1]
    for row in (0, 1):
        b0 = axs[4 * row].get_position()
        for t in fig.texts:
            x, y = t.get_position()
            if t.get_fontweight() == 'bold' and abs(y - (b0.y1 + 0.075)) < 1e-6:
                t.set_position((x, b0.y1 + 0.5 / h_in))


if __name__ == '__main__':
    for n in sys.argv[1:] or ('maintenance', 'stepmap', 'decomp', 'repair', 'causes'):
        print('==', n)
        run_p10(n)
