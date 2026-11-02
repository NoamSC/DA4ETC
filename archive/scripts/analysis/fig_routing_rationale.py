#!/usr/bin/env python
"""
Why the repair head is ROUTED, not applied everywhere (supports §5.2).
Two panels, from the head-deficit investigation (HEAD_DEFICIT_INVESTIGATION.md):

  (A) In-distribution (zero drift), a refit linear head on frozen embeddings trails
      the deployed end-to-end head by ~0.09 macro-F1 -- and this is UNIVERSAL across
      both datasets (the linear-probe gap), not a closed-world quirk.
  (B) It does not close with more labels: head accuracy plateaus well below deployed
      by ~80 labels/class.

Conclusion (annotated): keep the deployed prediction on un-drifted classes; swap in
the head only where degradation is flagged (routing). On an all-drifted benchmark
(CESNET forward) this reduces to replace-everywhere; on a timeline with un-drifted
stretches (closed-world early windows) routing is required.

Numbers are the measured diagnostics (scripts/analysis/diag_head_*.py).
Output: figs/repair/fig_routing_rationale.{png,pdf}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

# (A) in-distribution macro-F1, deployed vs best refit head (held-out, diag_head_metric/fp16)
INDIST = [  # label, deployed, head
    ('Closed-world\n(early)', 0.671, 0.603),
    ('Closed-world\n(quarter)', 0.716, 0.631),
    ('CESNET\n(Week-16)', 0.849, 0.755),
]
# (B) head micro-acc vs bank size, closed-world (diag_head_scaling), deployed dashed
SIZES = [5, 10, 25, 50, 80, 120]
SCALE = {
    'Closed-world (quarter)': ([0.657, 0.707, 0.749, 0.773, 0.790, 0.791], 0.871),
    'Closed-world (early)':   ([0.633, 0.698, 0.748, 0.774, 0.788, 0.793], 0.859),
}

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.4))

# Panel A
x = np.arange(len(INDIST)); w = 0.36
dep = [d for _, d, _ in INDIST]; hd = [h for _, _, h in INDIST]
axA.bar(x - w/2, dep, w, label='Deployed (end-to-end head)', color='#c0392b')
axA.bar(x + w/2, hd, w, label='Refit linear head (frozen emb.)', color='#145a32')
for i, (d, h) in enumerate(zip(dep, hd)):
    axA.annotate(f'−{d-h:.02f}', (i, max(d, h) + 0.01), ha='center', fontsize=9, color='#333')
axA.set_xticks(x); axA.set_xticklabels([l for l, _, _ in INDIST], fontsize=9)
axA.set_ylabel('Macro-$F_1$ (in-distribution, zero drift)')
axA.set_ylim(0, 1.0); axA.legend(fontsize=8, loc='upper left')
axA.set_title('(A) The refit head trails deployed in-distribution —\non BOTH datasets '
              '(the linear-probe gap)', fontsize=10)

# Panel B
for (name, (accs, dep)), c in zip(SCALE.items(), ['#145a32', '#27ae60']):
    axB.plot(SIZES, accs, 'o-', color=c, lw=1.8, ms=4, label=f'head — {name}')
    axB.axhline(dep, ls='--', color=c, lw=1, alpha=0.7)
    axB.annotate(f'deployed {dep:.2f}', (SIZES[-1], dep), fontsize=7, color=c,
                 va='bottom', ha='right')
axB.set_xlabel('Labels per class in the repair bank')
axB.set_ylabel('Head accuracy (in-distribution)')
axB.set_title('(B) More labels do not close it —\nthe head plateaus below deployed by ~80/class',
              fontsize=10)
axB.legend(fontsize=8, loc='lower right'); axB.grid(alpha=0.3)
axB.annotate('plateau', (95, 0.79), fontsize=9, color='#145a32')

fig.suptitle('Why repair is routed: the head fixes drifted classes but must not '
             'replace deployed on healthy ones', fontsize=11)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_routing_rationale.{ext}',
                dpi=170 if ext == 'png' else None)
print('saved figs/repair/fig_routing_rationale.{png,pdf}')


if __name__ == '__main__':
    pass
