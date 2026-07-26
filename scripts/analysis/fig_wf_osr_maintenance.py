"""Two-panel WF TemporalDrift maintenance figure: OSR-targeted repair on CE vs
ArcFace backbones (task 69). Reads the per-backbone JSONs written by
wf_osr_maintenance.py and overlays deployed / BBSE-Ours / flat / OSR-method curves.
"""
import sys as _sys, json
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FWD = ["day14", "day30", "day90", "day150", "day270"]
DAYS = [14, 30, 90, 150, 270]
STYLE = {
    'deployed':  ('#555555', '-.', 'Deployed (frozen)'),
    'flat':      ('#2b6ca3', '-o', 'Flat (all present classes)'),
    'ours_bbse': ('#27ae60', '-s', 'Ours: BBSE detector'),
    'osr_msp':     ('#c0392b', '--^', 'OSR: MSP'),
    'osr_entropy': ('#e08a2b', '--v', 'OSR: entropy'),
    'osr_maha':    ('#8e44ad', '--D', 'OSR: Mahalanobis'),
    'osr_maxcos':  ('#16a085', '--P', 'OSR: max-cos'),
}


def load(bk):
    p = _root / f'results/critics/wf_osr_maintenance_{bk}.json'
    return json.load(open(p)) if p.exists() else None


def panel(ax, data, title):
    dep = [data['curves']['ours_bbse'][s]['deployed'] for s in FWD]
    ax.plot(DAYS, dep, STYLE['deployed'][1], color=STYLE['deployed'][0],
            lw=1.6, label=STYLE['deployed'][2])
    for k in ['flat', 'ours_bbse', 'osr_msp', 'osr_entropy', 'osr_maha', 'osr_maxcos']:
        if k in data['curves']:
            y = [data['curves'][k][s]['repaired'] for s in FWD]
            col, ls, lab = STYLE[k]
            ax.plot(DAYS, y, ls, color=col, lw=1.8, label=lab, markersize=6)
    ax.set_xscale('log')
    ax.set_xticks(DAYS); ax.set_xticklabels(DAYS)
    ax.set_xlabel('days since training (log)')
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)


def main():
    ce = load('ce'); arc = load('arcface')
    n = sum(x is not None for x in (ce, arc))
    fig, axes = plt.subplots(1, max(n, 1), figsize=(7.5 * max(n, 1), 5.6), squeeze=False)
    axes = axes[0]
    i = 0
    if ce is not None:
        panel(axes[i], ce, 'CE backbone'); axes[i].set_ylabel('present-class macro-F1'); i += 1
    if arc is not None:
        panel(axes[i], arc, 'ArcFace backbone'); i += 1
    axes[0].legend(fontsize=8.5, loc='upper right', framealpha=0.95)
    fig.suptitle('WF TemporalDrift maintenance: OSR-detector-targeted repair vs BBSE-Ours / flat / deployed',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = _root / 'figs/critics/fig_wf_osr_maintenance.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print('wrote', out)


if __name__ == '__main__':
    main()
