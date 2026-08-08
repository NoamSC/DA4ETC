import sys
from pathlib import Path
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_utils.cesnet_labels import load_label_mapping

DS = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
SNI = 'weather.opera-api.com'
d, _ = load_label_mapping(DS)
IDX = d['opera-weather']
assert IDX == 122, IDX

# ---- Panel (a): F1 vs week, with full-week flow volume overlaid ----
c = np.load('figs_repro/isolation_scores_cache.npz', allow_pickle=True)
wn = c['week_nums']
f1 = c['F1_true'][:, IDX]
order = np.argsort(wn)
wn, f1 = wn[order], f1[order]

# Full-week flow counts from train.parquet (the true volume, not the 0.1 eval subsample).
vol_weeks = list(range(21, 31))
vol = {}
for w in vol_weeks:
    p = DS / f'WEEK-2022-{w}' / 'train.parquet'
    if not p.exists():
        continue
    t = pq.read_table(p, columns=['TLS_SNI']).to_pandas()
    vol[w] = int((t['TLS_SNI'].astype(str) == SNI).sum())
vw = np.array(sorted(vol))
vc = np.array([vol[w] for w in vw])


# ---- Panel (b): adoption of the new request pattern (single 573B vs 92B+390B pair) ----
def classify(sizes, dirs):
    if sizes is None:
        return 'other'
    c2s = [s for s, dd in zip(sizes, dirs) if dd == 1 and s > 0]
    app = list(c2s)
    if app and 450 <= app[0] <= 560:      # strip TLS ClientHello (~517B)
        app = app[1:]
    if app and app[0] <= 100:             # strip small handshake follow-up (~80B)
        app = app[1:]
    reqs = [s for s in app if s > 40]     # substantive application request packets
    if not reqs:
        return 'other'
    if 450 <= reqs[0] <= 700:             # one combined ~573B request
        return 'single'
    if reqs[0] <= 180 and len(reqs) >= 2 and 300 <= reqs[1] <= 480:  # 92B then ~390B pair
        return 'pair'
    return 'other'


adopt_weeks = [24, 25, 26]
frac_single, frac_pair = [], []
counts = {}
for w in adopt_weeks:
    t = pq.read_table(DS / f'WEEK-2022-{w}' / 'train.parquet',
                      columns=['TLS_SNI', 'PPI_SIZES', 'PPI_DIRECTIONS']).to_pandas()
    g = t[t['TLS_SNI'].astype(str) == SNI]
    n = len(g)
    cats = g.apply(lambda r: classify(r['PPI_SIZES'], r['PPI_DIRECTIONS']), axis=1)
    s = (cats == 'single').sum()
    pr = (cats == 'pair').sum()
    frac_single.append(s / n)
    frac_pair.append(pr / n)
    counts[w] = (n, s, pr)
    print(f'week {w}: n={n} single={s} ({s/n:.1%}) pair={pr} ({pr/n:.1%})')

# ---- draw ----
fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.3))

# (a) F1 (left axis) + volume (right axis)
l1, = axA.plot(wn, f1, '-o', color='#1f4e79', ms=4, lw=1.8, label='per-class F1')
axA.axvline(25, color='#c0392b', ls='--', lw=1.4)
axA.annotate('week 25\n(2022-06-20..26)', xy=(25, 0.373), xytext=(27.3, 0.62),
             color='#c0392b', fontsize=9,
             arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.2))
axA.set_xlabel('dataset week (2022)')
axA.set_ylabel('per-class F1', color='#1f4e79')
axA.tick_params(axis='y', labelcolor='#1f4e79')
axA.set_ylim(-0.03, 1.03)
axA.set_xlim(20.5, 30.5)
axA.grid(alpha=0.3)

axA2 = axA.twinx()
l2, = axA2.plot(vw, vc, '-s', color='#7f8c8d', ms=4, lw=1.5, label='weekly flow volume')
axA2.set_ylabel('flows in train.parquet', color='#7f8c8d')
axA2.tick_params(axis='y', labelcolor='#7f8c8d')
axA.set_title('(a) F1 falls at w25 while volume is still healthy')
axA.legend(handles=[l1, l2], loc='center left', fontsize=8)

# (b) request-pattern adoption
x = np.arange(len(adopt_weeks))
bw = 0.38
axB.bar(x - bw / 2, [100 * v for v in frac_single], bw,
        color='#2471a3', label='single ~573B request (old)')
axB.bar(x + bw / 2, [100 * v for v in frac_pair], bw,
        color='#e67e22', label='92B + ~390B pair (new)')
for xi, v in zip(x - bw / 2, frac_single):
    axB.text(xi, 100 * v + 1.5, f'{100*v:.0f}%', ha='center', fontsize=8, color='#2471a3')
for xi, v in zip(x + bw / 2, frac_pair):
    axB.text(xi, 100 * v + 1.5, f'{100*v:.0f}%', ha='center', fontsize=8, color='#e67e22')
axB.set_xticks(x)
axB.set_xticklabels([f'w{w}' for w in adopt_weeks])
axB.set_ylabel('% of opera-weather flows')
axB.set_ylim(0, 85)
axB.set_xlabel('dataset week (2022)')
axB.set_title('(b) request split adopted across w24→w26')
axB.legend(loc='upper center', fontsize=8)
axB.grid(alpha=0.3, axis='y')

fig.tight_layout()
out = Path('docs/drift_case_studies/opera-weather.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
print('wrote', out)
print('volume:', dict(zip(vw.tolist(), vc.tolist())))
