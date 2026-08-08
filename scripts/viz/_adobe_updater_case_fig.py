import sys
from pathlib import Path
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_utils.cesnet_labels import load_label_mapping

DS = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
d, _ = load_label_mapping(DS)
IDX = d['adobe-updater']
assert IDX == 8, IDX

# Panel (a): F1 vs week
c = np.load('figs_repro/isolation_scores_cache.npz', allow_pickle=True)
wn = c['week_nums']
f1 = c['F1_true'][:, IDX]
order = np.argsort(wn)
wn, f1 = wn[order], f1[order]

# Panel (b): per-week median/p75 DURATION vs flat volume/bytes, w33-35
weeks = [33, 34, 35]
med_dur, p75_dur, vol, med_bytes = [], [], [], []
for w in weeks:
    t = pq.read_table(DS / f'WEEK-2022-{w}' / 'train.parquet',
                      columns=['APP', 'DURATION', 'BYTES']).to_pandas()
    g = t[t['APP'] == 'adobe-updater']
    med_dur.append(g['DURATION'].median())
    p75_dur.append(g['DURATION'].quantile(0.75))
    vol.append(len(g))
    med_bytes.append(g['BYTES'].median())

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.2))

# (a) F1 vs week with week-35 jump marked
axA.plot(wn, f1, '-o', color='#1f4e79', ms=3.5, lw=1.6)
axA.axvline(35, color='#c0392b', ls='--', lw=1.4)
axA.annotate('week 34→35\n(onset Aug 29–Sep 4)',
             xy=(35, 0.317), xytext=(38, 0.60),
             color='#c0392b', fontsize=9,
             arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2))
axA.set_xlabel('dataset week (2022)')
axA.set_ylabel('per-class F1')
axA.set_ylim(-0.03, 1.03)
axA.set_title('(a) adobe-updater F1: 0.94→0.78→0.32, partial')
axA.grid(alpha=0.3)

# (b) median/p75 DURATION collapse alongside flat volume + bytes
x = np.arange(len(weeks))
l1, = axB.plot(x, med_dur, '-o', color='#1f4e79', ms=6, lw=1.8, label='median DURATION (s)')
l2, = axB.plot(x, p75_dur, '--s', color='#2980b9', ms=5, lw=1.4, label='p75 DURATION (s)')
axB.set_ylabel('DURATION (s)', color='#1f4e79')
axB.tick_params(axis='y', labelcolor='#1f4e79')
axB.set_ylim(0, max(p75_dur) * 1.15)
for xi, yi in zip(x, med_dur):
    axB.annotate('%.1fs' % yi, (xi, yi), textcoords='offset points',
                 xytext=(0, 8), ha='center', fontsize=8, color='#1f4e79')

axB2 = axB.twinx()
# normalise flat channels to their w33 value so both sit near 1.0 and read as flat
vol_n = np.array(vol, float) / vol[0]
byt_n = np.array(med_bytes, float) / med_bytes[0]
l3, = axB2.plot(x, vol_n, '-^', color='#27ae60', ms=5, lw=1.4, label='flow volume (×w33)')
l4, = axB2.plot(x, byt_n, '-D', color='#e67e22', ms=4.5, lw=1.4, label='median BYTES (×w33)')
axB2.axhline(1.0, color='#7f8c8d', ls=':', lw=0.9)
axB2.set_ylabel('relative to week 33 (×)', color='#7f7f7f')
axB2.set_ylim(0, 1.6)

axB.set_xticks(x)
axB.set_xticklabels(['w33\n(0.94)', 'w34\n(0.78)', 'w35\n(0.32)'])
axB.set_xlabel('dataset week (F1)')
axB.set_title('(b) DURATION is the only mover; volume/bytes flat')
axB.grid(alpha=0.3)
axB.legend(handles=[l1, l2, l3, l4], loc='upper right', fontsize=8)

fig.tight_layout()
out = Path('docs/drift_case_studies/adobe-updater.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
print('wrote', out)
print('med_dur', [round(v, 2) for v in med_dur])
print('vol', vol, 'med_bytes', med_bytes)
