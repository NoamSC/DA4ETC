#!/usr/bin/env python
"""Critic recompute for the self-training (NetTTT-style) baseline.

Recomputes per-week accuracy + P2 macro-F1 (all-180, embedding subsample) for
baseline_netttt_st_w16 vs the untouched frozen model, then does a per-
application autopsy: where does the F1 damage land (drifted vs healthy apps),
and how does it relate to pseudo-label composition/precision.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
ST = ROOT / 'results/inference/baseline_netttt_st_w16'
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
WEEKS = list(range(17, 53))


def perclass_f1(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


acc_st, acc_van, p2_st, p2_van = {}, {}, {}, {}
f1_st_w, f1_van_w = [], []          # per-week per-class F1 (subsample)
pl_count = np.zeros(N)               # pseudo-labels assigned to class (by pseudo label)
pl_correct = np.zeros(N)
true_count = np.zeros(N)             # true class counts in full sample
mis = 0
for w in WEEKS:
    d = np.load(ST / f'WEEK-2022-{w:02d}.npz')
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    t, pr, vp, mask = d['true_labels'], d['pred_labels'], d['vanilla_pred_labels'], d['pseudo_mask']
    tv, prv, sub = v['true_labels'], v['pred_labels'], v['embedding_indices']
    assert np.array_equal(t, tv), f'wk{w} unaligned'
    mis += int((vp != prv).sum())
    acc_st[w] = float((pr == t).mean()); acc_van[w] = float((prv == t).mean())
    fs = perclass_f1(t[sub], pr[sub]); fv = perclass_f1(tv[sub], prv[sub])
    f1_st_w.append(fs); f1_van_w.append(fv)
    p2_st[w] = float(fs.mean()); p2_van[w] = float(fv.mean())
    plab = vp[mask]; ptru = t[mask]
    np.add.at(pl_count, plab, 1)
    np.add.at(pl_correct, plab, (plab == ptru).astype(float))
    np.add.at(true_count, t, 1)

f1_st_w = np.stack(f1_st_w); f1_van_w = np.stack(f1_van_w)
mst, mvan = f1_st_w.mean(0), f1_van_w.mean(0)   # per-class mean F1 across 36 wks
diff = mst - mvan

FQ = [i for i, w in enumerate(WEEKS) if w >= 41]
res = {
    'vanilla_pred_mismatch_total': mis,
    'P2_whole': {'self_training': float(np.mean(list(p2_st.values()))),
                 'untouched': float(np.mean(list(p2_van.values())))},
    'P2_final_quarter': {'self_training': float(f1_st_w[FQ].mean(1).mean()),
                         'untouched': float(f1_van_w[FQ].mean(1).mean())},
    'acc_whole': {'self_training': float(np.mean(list(acc_st.values()))),
                  'untouched': float(np.mean(list(acc_van.values())))},
    'weeks_st_worse_p2': int(sum(p2_st[w] < p2_van[w] for w in WEEKS)),
    'weeks_st_worse_acc': int(sum(acc_st[w] < acc_van[w] for w in WEEKS)),
}
print(json.dumps(res, indent=1))

names = None
try:
    import sys
    sys.path.insert(0, str(ROOT / 'scripts/train'))
    sys.path.insert(0, str(ROOT))
    from data_utils.cesnet_labels import load_label_mapping
    lm, _ = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    inv = {v: k for k, v in lm.items()}
    names = [inv.get(i, str(i)) for i in range(N)]
except Exception as e:
    print('name mapping unavailable:', e)
    names = [str(i) for i in range(N)]

order = np.argsort(diff)
print('\n=== 10 biggest per-app mean-F1 DROPS (self-training - untouched) ===')
print(f"{'app':28s} {'dF1':>7s} {'unt.F1':>7s} {'st.F1':>6s} {'PL/wk':>8s} {'PLprec':>7s} {'n/wk':>8s}")
for c in order[:10]:
    prec = pl_correct[c] / pl_count[c] if pl_count[c] else float('nan')
    print(f'{names[c]:28s} {diff[c]:+.3f} {mvan[c]:7.3f} {mst[c]:6.3f} '
          f'{pl_count[c]/36:8.1f} {prec:7.3f} {true_count[c]/36:8.0f}')
print('\n=== 10 biggest GAINS ===')
for c in order[::-1][:10]:
    prec = pl_correct[c] / pl_count[c] if pl_count[c] else float('nan')
    print(f'{names[c]:28s} {diff[c]:+.3f} {mvan[c]:7.3f} {mst[c]:6.3f} '
          f'{pl_count[c]/36:8.1f} {prec:7.3f} {true_count[c]/36:8.0f}')

# damage vs health: bucket classes by untouched F1
print('\n=== damage by untouched-F1 bucket (mean dF1, n classes) ===')
for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
    m = (mvan >= lo) & (mvan < hi)
    print(f'untouched F1 [{lo:.1f},{hi:.1f}): n={m.sum():3d}  mean dF1 {diff[m].mean():+.4f}'
          f'  mean PL/wk {pl_count[m].sum()/36/max(m.sum(),1):9.1f}')

# pseudo-label coverage: classes with essentially no pseudo-labels
nopl = pl_count / 36 < 5
print(f'\nclasses with <5 pseudo-labels/week: {nopl.sum()}, their mean dF1 {diff[nopl].mean():+.4f}, mean untouched F1 {mvan[nopl].mean():.3f}')
haspl = ~nopl
print(f'classes with >=5 PL/week: {haspl.sum()}, mean dF1 {diff[haspl].mean():+.4f}, mean untouched F1 {mvan[haspl].mean():.3f}')

# top-heaviness of pseudo-label mass
frac = np.sort(pl_count)[::-1].cumsum() / pl_count.sum()
print(f'pseudo-label mass in top 10 classes: {frac[9]:.1%}; top 30: {frac[29]:.1%}')

json.dump({'per_week_p2_st': p2_st, 'per_week_p2_van': p2_van,
           'per_week_acc_st': acc_st, 'per_week_acc_van': acc_van,
           'perclass_meanF1_st': mst.tolist(), 'perclass_meanF1_van': mvan.tolist(),
           'pl_count': pl_count.tolist(), 'pl_prec': (pl_correct / np.maximum(pl_count, 1)).tolist(),
           'names': names},
          open(ROOT / 'results/critics/netttt_critique_data.json', 'w'), indent=1)
print('\nsaved results/critics/netttt_critique_data.json')
