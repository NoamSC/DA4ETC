#!/usr/bin/env python
"""Side-by-side montage: (a) the kchoice budget curve (labeled flows per week) and
(b) the apps-updated K-family view, so the two label-cost axes sit together.
Loads the two rendered panel PNGs and places them in one 1x2 figure with (a)/(b)
tags. Writes figs_repro/fig_kchoice_sidebyside.{png,pdf}.
"""
import os
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
LEFT = ROOT / 'figs_repro/fig_kchoice_retrain_combined.png'     # (a) labels/week
RIGHT = ROOT / 'figs_repro/fig_kchoice_apps_updated.png'        # (b) apps updated/week

imgs = [mpimg.imread(LEFT), mpimg.imread(RIGHT)]
# width ratio from native pixel aspect so neither panel is distorted
wr = [im.shape[1] / im.shape[0] for im in imgs]
H = 4.6
fig, axes = plt.subplots(1, 2, figsize=(H * sum(wr), H),
                         gridspec_kw={'width_ratios': wr})
for ax, im, tag in zip(axes, imgs, ['(a)', '(b)']):
    ax.imshow(im); ax.axis('off')
    ax.text(0.005, 0.99, tag, transform=ax.transAxes, ha='left', va='top',
            fontsize=15, fontweight='bold')
plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)

for ext in ('png', 'pdf'):
    p = ROOT / f'figs_repro/fig_kchoice_sidebyside.{ext}'
    fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))
