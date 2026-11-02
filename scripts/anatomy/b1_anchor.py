#!/usr/bin/env python
"""QUIC final-quarter anchors on the SAME rows as the repair heads (repair pool rows of each FQ
week; 50-app macro-F1) and on all test rows: static (source 2024-W41) and weekly retrain (each FQ
week's own model, checkpoint on a held-out part of that week's TRAIN split; diagonal scoring).
Prior-corrected anchors (from the saved softmax): the class-balanced anchor trains under a uniform
prior, so it is also scored with the same correction the repair heads get (uniform -> frozen source
prior, the "frozen, uniform pi_s" column) and with its own week's train-split prior (known to a
full-label retrain). The unbalanced anchor already carries its own week's prior; it is also scored
re-weighted to the frozen source prior.
Also absolute macro-F1 and gain over static for every repair result in results/anatomy/quic/repair/*.json (no gap closed on QUIC).
Output: results/anatomy/quic/repair/anchors.json and results/anatomy/b1_repair_summary.md"""
import glob
import json
import numpy as np
import pandas as pd

B = '/home/anatbr/students/noamshakedc/da4etc/results/anatomy'
classes = json.load(open(f'{B}/b1_quic_anatomy.json'))['classes']
c2i = {c: i for i, c in enumerate(classes)}
N = len(classes)
fq = json.load(open(f'{B}/quic/fq_weeks.json'))


def mf1(y, p):
    tp = np.bincount(y[y == p], minlength=N)[:N].astype(float)
    den = np.bincount(p, minlength=N)[:N] + np.bincount(y, minlength=N)[:N]
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


rows = {}
p_src = np.bincount(np.load(f'{B}/quic/repair_pool/2024-W41.npz')['lab'], minlength=N)[:N].astype(float)
p_src = p_src / p_src.sum()


def lsm(npz):
    return np.log(np.clip(npz['softmax'].astype(np.float32), 1e-12, None))


for w in fq:
    pool = np.load(f'{B}/quic/repair_pool/{w}.npz')
    pos, ylab = pool['pos'], pool['lab']
    st = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')['pred'].astype(int)
    rt = np.load(f'{B}/quic/infer_retrain_{w}/{w}.npz')
    rcls = list(rt['classes'])
    assert rcls == classes, 'class order differs'
    rpred = rt['pred'].astype(int)
    import os
    bp = f'{B}/quic/infer_retrainbal_{w}/{w}.npz'
    bpred = np.load(bp)['pred'].astype(int) if os.path.exists(bp) else None
    lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    tr = lab[(lab.SPLIT == 'train') & lab.APP.isin(classes)].drop_duplicates('ROWKEY')['APP'].map(c2i).to_numpy()
    p_own = np.bincount(tr, minlength=N)[:N] + 1e-6
    p_own = p_own / p_own.sum()
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')['rowkey']).map(lab).to_numpy()
    keep = np.isin(app, classes)
    yall = np.array([c2i[a] for a in app[keep]])
    rows[w] = dict(static_pool=mf1(ylab, st[pos]), retrain_pool=mf1(ylab, rpred[pos]),
                   static_all=mf1(yall, st[keep]), retrain_all=mf1(yall, rpred[keep]))
    rows[w]['retrain_srcprior_pool'] = mf1(ylab, (lsm(rt)[pos] + np.log(p_src) - np.log(p_own)).argmax(1))
    if bpred is not None:
        lb = lsm(np.load(bp))[pos]
        rows[w].update(retrainbal_pool=mf1(ylab, bpred[pos]), retrainbal_all=mf1(yall, bpred[keep]),
                       retrainbal_srcprior_pool=mf1(ylab, (lb + np.log(p_src)).argmax(1)),
                       retrainbal_ownprior_pool=mf1(ylab, (lb + np.log(p_own)).argmax(1)))
keys = set.intersection(*[set(v) for v in rows.values()])
an = {k: float(np.mean([rows[w][k] for w in fq])) for k in sorted(keys)}
json.dump(dict(per_week=rows, fq=an, fq_weeks=fq), open(f'{B}/quic/repair/anchors.json', 'w'), indent=1)
BAL = 'retrainbal_pool' in an
# QUIC is reported as absolute macro-F1 and gain over static; the weekly retrains are reference lines,
# not upper bounds (user decision 2026-11-01: repairs accumulate many weeks of labels while 1:100
# sampling leaves rare apps thin in any single week), so there is no gap-closed column.
L = ['# QUICEXT-25 repair summary (final quarter = last 12 used weeks; 50-app macro-F1 on the repair pool rows; auto-generated)', '',
     'Reference lines (not upper bounds):', '',
     '| reference | macro-F1 | gain over static |', '|---|---|---|',
     f"| static (source 2024-W41) | {an['static_pool']:.3f} | – |",
     f"| weekly retrain, unbalanced, checkpoint by accuracy | {an['retrain_pool']:.3f} | {an['retrain_pool'] - an['static_pool']:+.3f} |",
     f"| weekly retrain, unbalanced, re-weighted to the frozen source prior | {an['retrain_srcprior_pool']:.3f} | {an['retrain_srcprior_pool'] - an['static_pool']:+.3f} |"]
if BAL:
    L += [f"| weekly retrain, class-balanced, checkpoint by mean per-app recall | {an['retrainbal_pool']:.3f} | {an['retrainbal_pool'] - an['static_pool']:+.3f} |",
          f"| same + frozen source prior (the heads' 'frozen, uniform pi_s' correction) | {an['retrainbal_srcprior_pool']:.3f} | {an['retrainbal_srcprior_pool'] - an['static_pool']:+.3f} |",
          f"| same + its own week's train-split prior | {an['retrainbal_ownprior_pool']:.3f} | {an['retrainbal_ownprior_pool'] - an['static_pool']:+.3f} |"]
L += ['', f"All test rows: static {an['static_all']:.3f}, unbalanced retrain {an['retrain_all']:.3f}"
      + (f", class-balanced retrain {an['retrainbal_all']:.3f}" if BAL else '') + '.', '',
      '| head | K | stopping rule | seeds | labels/wk | no prior | BBSE | frozen source prior | BBSE, uniform pi_s | frozen, uniform pi_s | best | gain over static (best) |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|']
HEAD = {'refit': 'last-layer refit', 'ft': 'full fine-tune',
        'scratch': 'scratch, lr 3e-3 (TLS recipe; diverged, epoch-1/2 checkpoint)',
        'scratch+lr1e-3': 'scratch, lr 1e-3 (deviation from the TLS recipe)'}
STOP = {'n/a': 'none (fixed 200 iterations)', 'acc': 'accuracy', 'balacc': 'mean per-app recall'}
PRI = ('none', 'bbse', 'src_frozen', 'bbse_unif_s', 'src_frozen_unif_s')
res = {}
files = sorted(glob.glob(f'{B}/quic/repair/*_K*_S*_seed*.json'))
v2 = {f.replace('_v2.json', '.json') for f in files if f.endswith('_v2.json')}
for f in files:
    if f in v2:              # superseded by its _v2 rerun (adds uniform-pi_s priors)
        continue
    r = json.load(open(f))
    if any(str(r.get('tag', '')).endswith(x) for x in ('ctrl', 'diag', 'smoke')):   # controls/diagnostics, not results
        continue
    if 'fq_by_prior' not in r:
        continue
    head = r['head'] + (f"+{r['tag']}" if r.get('tag') else '')
    res.setdefault((head, r['K'], r.get('stop', 'acc' if r['head'] != 'refit' else 'n/a')), []).append(r)
summary = {}
for (h, K, stop), rs in sorted(res.items()):
    m = {p: (float(np.mean([r['fq_by_prior'][p] for r in rs])), float(np.std([r['fq_by_prior'][p] for r in rs])))
         for p in PRI if p in rs[0]['fq_by_prior']}
    best_p = max(m, key=lambda p: m[p][0])
    gain = m[best_p][0] - an['static_pool']
    summary[f'{h}_K{K}_stop{stop}'] = dict(seeds=len(rs), labels_per_week=float(np.mean([r['labels_per_week'] for r in rs])),
                                           fq=m, best_prior=best_p, best=m[best_p][0], gain_over_static=gain)
    cell = lambda p: '–' if p not in m else f"{m[p][0]:.3f}" + (f" ± {m[p][1]:.3f}" if len(rs) > 1 else '')  # noqa: E731
    L.append(f"| {HEAD.get(h, h)} | {'max' if K >= 10**6 else K} | {STOP.get(stop, stop)} | {len(rs)} | "
             f"{np.mean([r['labels_per_week'] for r in rs]):,.0f} | " + ' | '.join(cell(p) for p in PRI)
             + f" | {m[best_p][0]:.3f} ({best_p}) | {gain:+.3f} |")
json.dump(dict(anchors=an, summary=summary), open(f'{B}/quic/repair/summary.json', 'w'), indent=1)
open(f'{B}/b1_repair_summary.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
