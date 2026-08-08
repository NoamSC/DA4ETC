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
IDX = d['gitlab']
assert IDX == 70, IDX

# Panel (a): F1 vs week
c = np.load('figs_repro/isolation_scores_cache.npz', allow_pickle=True)
wn = c['week_nums']
f1 = c['F1_true'][:, IDX]
order = np.argsort(wn)
wn, f1 = wn[order], f1[order]

# Panel (b): per-day median DURATION / PACKETS around onset
cols = ['TLS_SNI', 'TIME_FIRST', 'DURATION', 'PACKETS']
frames = []
for w in (34, 35):
    t = pq.read_table(DS / f'WEEK-2022-{w}' / 'train.parquet', columns=cols).to_pandas()
    frames.append(t[t['TLS_SNI'].astype(str).str.contains('gitlab.fit.cvut.cz', na=False)])
g = pd.concat(frames)
g['date'] = pd.to_datetime(g['TIME_FIRST']).dt.date
day = g.groupby('date').agg(medDUR=('DURATION', 'median'),
                            medPKT=('PACKETS', 'median')).reset_index()
day = day[(day['date'] >= pd.to_datetime('2022-08-21').date()) &
          (day['date'] <= pd.to_datetime('2022-09-02').date())]
dates = pd.to_datetime(day['date'])

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.2))

# (a)
axA.plot(wn, f1, '-o', color='#1f4e79', ms=3.5, lw=1.6)
axA.axvline(35, color='#c0392b', ls='--', lw=1.4)
axA.annotate('week 34\xe2\x86\x9235\n(onset Aug 27\xe2\x80\x9328)'.encode('latin1').decode('utf-8'),
             xy=(35, 0.40), xytext=(38, 0.62),
             color='#c0392b', fontsize=9,
             arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2))
axA.set_xlabel('dataset week (2022)')
axA.set_ylabel('per-class F1')
axA.set_ylim(-0.03, 1.03)
axA.set_title('(a) gitlab F1 collapses and stays at 0')
axA.grid(alpha=0.3)

# (b)
l1, = axB.plot(dates, day['medDUR'], '-o', color='#1f4e79', ms=4, lw=1.6,
               label='median DURATION (s)')
axB.set_ylabel('median DURATION (s)', color='#1f4e79')
axB.tick_params(axis='y', labelcolor='#1f4e79')
axB.axvspan(pd.to_datetime('2022-08-27'), pd.to_datetime('2022-08-28'),
            color='#c0392b', alpha=0.13)
axB.axvline(pd.to_datetime('2022-08-22'), color='#7f8c8d', ls=':', lw=1.1)
axB.axvline(pd.to_datetime('2022-08-30'), color='#7f8c8d', ls=':', lw=1.1)
axB.text(pd.to_datetime('2022-08-22'), 305, ' 15.3.1', color='#7f8c8d', fontsize=7.5, rotation=90, va='top')
axB.text(pd.to_datetime('2022-08-30'), 305, ' 15.3.2', color='#7f8c8d', fontsize=7.5, rotation=90, va='top')

axB2 = axB.twinx()
l2, = axB2.plot(dates, day['medPKT'], '-s', color='#e67e22', ms=4, lw=1.6,
                label='median PACKETS')
axB2.set_ylabel('median PACKETS', color='#e67e22')
axB2.tick_params(axis='y', labelcolor='#e67e22')

axB.set_xlabel('day (2022)')
axB.set_title('(b) per-day flow structure cliff (Aug 27–28)')
axB.set_xticks(dates[::2])
axB.set_xticklabels([dt.strftime('%m-%d') for dt in dates[::2]], rotation=45, ha='right', fontsize=8)
axB.grid(alpha=0.3)
axB.legend(handles=[l1, l2], loc='center left', fontsize=8)

fig.tight_layout()
out = Path('docs/drift_case_studies/gitlab.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
print('wrote', out)
