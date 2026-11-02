#!/usr/bin/env python
"""Why a one-week retrain is not an upper bound on QUICEXT-25: per-app label supply.
For each final-quarter week w (50 apps):
  - week_train   = rows of the app in week w's TRAIN split (what the weekly-retrain anchor sees)
  - bank (K=max) = source rows (150/app) + lab recordings accumulated over all forward weeks before w
                   (lag 1), exactly as the repair heads build it (b1_repair.record, imported)
  - anchor per-app F1 on the repair pool rows: unbalanced retrain (argmax) and class-balanced
    retrain + frozen source prior
Summaries: apps with < 500 / < 2,000 week_train rows; median ratio bank / week_train for the rarest
10 apps vs the commonest 10; Spearman rho(anchor per-app F1, log week_train) per week.
If the scratch lr 1e-3 runs exist (per_app_f1_src_frozen_unif_s), also per-app (scratch - anchor)
vs rarity. Output: results/anatomy/b1_rare_apps.{json,md}. Aggregates only.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_repair as R  # noqa: E402

B = R.B
classes, fwd, fq = R.meta_info()
N = len(classes)
c2i = {c: i for i, c in enumerate(classes)}


def per_class_f1(y, p):
    return R.per_class_f1(y, p, N)


def main():
    src = R.load_pool(R.SRC)
    src_rows, _ = R.src_val_rows(src['lab'], N)
    src_cnt = np.bincount(src['lab'][src_rows], minlength=N)[:N]
    rec, _ = R.record(fwd, N, R.K_MAX, 1, 0)
    rec_cnt = {u: np.bincount(R.load_pool(u)['lab'][rec[u]], minlength=N)[:N] if len(rec[u]) else np.zeros(N, int)
               for u in fwd}
    p_src = np.bincount(src['lab'], minlength=N)[:N].astype(float)
    p_src /= p_src.sum()
    sc = {}
    for stop in ('', '_stopbalacc'):
        f = f'{R.OUT}/scratch_K{R.K_MAX}_S1_seed0{stop}_lr1e-3.json'
        if os.path.exists(f):
            sc[stop or '_stopacc'] = json.load(open(f))['per_week']
    out, rows = {}, []
    for w in fq:
        k = fwd.index(w)
        bank = src_cnt + sum(rec_cnt[u] for u in fwd[:k])
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        tr = lab[(lab.SPLIT == 'train') & lab.APP.isin(classes)].drop_duplicates('ROWKEY')['APP'].map(c2i).to_numpy()
        wk = np.bincount(tr, minlength=N)[:N]
        pool = np.load(f'{R.PD}/{w}.npz')
        pos, y = pool['pos'], pool['lab']
        ru = np.load(f'{B}/quic/infer_retrain_{w}/{w}.npz')['pred'].astype(int)[pos]
        sb = np.load(f'{B}/quic/infer_retrainbal_{w}/{w}.npz')['softmax'][pos].astype(np.float32)
        rb = (np.log(np.clip(sb, 1e-12, None)) + np.log(p_src)).argmax(1)
        f_ru, f_rb = per_class_f1(y, ru), per_class_f1(y, rb)
        order = np.argsort(wk)
        rare, common = order[:10], order[-10:]
        okm = ~np.isnan(f_rb)
        d = dict(week_train_min=int(wk.min()), week_train_median=float(np.median(wk)),
                 n_apps_lt500=int((wk < 500).sum()), n_apps_lt2000=int((wk < 2000).sum()),
                 bank_min=int(bank.min()), bank_median=float(np.median(bank)),
                 ratio_bank_over_week_rare10=float(np.median(bank[rare] / np.maximum(wk[rare], 1))),
                 ratio_bank_over_week_common10=float(np.median(bank[common] / np.maximum(wk[common], 1))),
                 anchor_bal_f1_rare10=float(np.nanmean(f_rb[rare])), anchor_bal_f1_common10=float(np.nanmean(f_rb[common])),
                 anchor_unbal_f1_rare10=float(np.nanmean(f_ru[rare])), anchor_unbal_f1_common10=float(np.nanmean(f_ru[common])),
                 rho_anchor_bal_f1_vs_logweek=float(spearmanr(f_rb[okm], np.log1p(wk[okm])).correlation))
        for key, pw in sc.items():
            if w in pw and pw[w].get('per_app_f1_src_frozen_unif_s'):
                fs = np.array([np.nan if v is None else v for v in pw[w]['per_app_f1_src_frozen_unif_s']], float)
                diff = fs - f_rb
                ok = ~np.isnan(diff)
                d[f'scratch{key}_minus_anchor_rare10'] = float(np.nanmean(diff[rare]))
                d[f'scratch{key}_minus_anchor_common10'] = float(np.nanmean(diff[common]))
                d[f'rho_scratch{key}_minus_anchor_vs_logweek'] = float(spearmanr(diff[ok], np.log1p(wk[ok])).correlation)
        out[w] = d
        rows.append(d)
    agg = {k: float(np.mean([r[k] for r in rows if k in r])) for k in rows[0]}
    R_ = dict(per_week=out, fq_mean=agg)
    with open(f'{B}/b1_rare_apps.json', 'w') as fh:
        json.dump(R_, fh, indent=1)
    L = ['# QUICEXT-25: per-app label supply, one week vs the accumulated bank (final quarter; auto-generated)', '',
         '| quantity (mean over the 12 final-quarter weeks) | value |', '|---|---|']
    for k, v in agg.items():
        L.append(f'| {k} | {v:.3f} |' if abs(v) < 100 else f'| {k} | {v:,.0f} |')
    open(f'{B}/b1_rare_apps.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
