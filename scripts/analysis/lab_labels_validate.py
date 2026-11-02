#!/usr/bin/env python
"""Validate the lab-labels pipeline before trusting any grid number.

1. Re-implementation check: lab_labels_grid run in SHIPPED-LIKE settings (true-app
   selection, lag 0, no session limits) on the quick weeks, compared week by week with
   the shipped JSONs:
     all/equal  vs wide_allocation_ablation_repro.json flat_perapp
     all/bbse   vs  ... flat_bbse          all/w16 vs ... flat_src
     degraded/gated vs k5_bbse_ablation_repro.json 'full (BBSE+accum, K=5)'
2. Leak at (roughly) equal budget: label-free tau=0.22 (~72 flagged apps/wk, vs ~70 for
   the gated panel), both in shipped-like and lab settings.
3. Join discrimination: label-match fraction of the WRONG sampler permutations (wk 17).
4. Detector panel provenance: recompute R_rlls for week 30 from the new and the old
   backbone and compare with figs_repro/estimator_variants_cache.npz.

OUT: results/critics_repro/lab_labels/validate/summary.json (+ one json per run)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/data_prep'))
import lab_labels_grid as G                       # noqa: E402  (sets env + paths)
import numpy as np                                # noqa: E402

OUT = G.BASE / 'validate'
WEEKS = G.QUICK_WEEKS


def shipped_curves():
    wa = json.load(open(ROOT / 'results/critics_repro/wide_allocation_ablation_repro.json'))['all_arms']
    k5 = json.load(open(ROOT / 'results/critics_k5/k5_bbse_ablation_repro.json'))['per_week']
    return {'flat_perapp': wa['flat_perapp']['per_week'], 'flat_bbse': wa['flat_bbse']['per_week'],
            'flat_src': wa['flat_src']['per_week'],
            'k5_full': k5['full (BBSE+accum, K=5)']}


def main():
    D = G.DEFAULT
    runs = {
        'all_equal_shippedlike': (dict(D, tau=None, lag=0, limits='none'), 'flat_perapp'),
        'all_bbse_shippedlike': (dict(D, tau=None, split='bbse', lag=0, limits='none'), 'flat_bbse'),
        'all_w16_shippedlike': (dict(D, tau=None, split='w16', lag=0, limits='none'), 'flat_src'),
        'deg_gated_shippedlike_v2': (dict(D, scope='degraded', gates='shipped', lag=0, limits='none'), 'k5_full'),
        'deg_free_t022_shippedlike': (dict(D, scope='degraded', tau=0.22, lag=0, limits='none'), 'k5_full'),
        'deg_free_t022_lab': (dict(D, scope='degraded', tau=0.22), None),
        'deg_gated_lab_v2': (dict(D, scope='degraded', gates='shipped'), None),
    }
    ship = shipped_curves()
    ctx = G.Ctx(need_gated=True)
    summ = {'weeks': WEEKS, 'runs': {}}
    for name, (cfg, ref) in runs.items():
        if (OUT / f'{name}.json').exists():          # reuse a finished run
            o = json.load(open(OUT / f'{name}.json'))
        else:
            o = G.run_point(ctx, name, dict(cfg=cfg, seed=0), WEEKS,
                            int(G.os.environ.get('SLURM_CPUS_PER_TASK', 4)), OUT)
        row = dict(mean=float(np.mean([o['per_week'][str(w)] for w in WEEKS])),
                   labels_per_recording_week=o['labels_per_recording_week'],
                   apps_targeted_per_recording_week=o['apps_targeted_per_recording_week'],
                   per_week={str(w): o['per_week'][str(w)] for w in WEEKS})
        if ref:
            sv = [ship[ref][str(w)] for w in WEEKS]
            row['shipped_ref'] = ref
            row['shipped_mean'] = float(np.mean(sv))
            row['diff_per_week'] = {str(w): o['per_week'][str(w)] - ship[ref][str(w)] for w in WEEKS}
            row['diff_mean'] = row['mean'] - row['shipped_mean']
        summ['runs'][name] = row
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in row.items() if k != 'per_week'}), flush=True)

    # 3. join discrimination
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    sys.path.insert(0, str(ROOT))
    from data_utils.cesnet_labels import load_label_mapping
    import lab_labels_metadata as LM
    root = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    lm, _ = load_label_mapping(root)
    z = np.load(G.INF_DIR / 'WEEK-2022-17.npz')
    df = pq.read_table(root / 'WEEK-2022-17/test.parquet', columns=['APP']).to_pandas()
    df = df[df['APP'].isin(lm)]
    fs = int(np.random.RandomState(42).randint(0, 2**31 - 1))
    lab_df = df.sample(frac=0.1, random_state=fs).reset_index(drop=True)['APP'].map(lm).to_numpy()
    summ['join_discrimination_wk17'] = {name: float((lab_df[p] == z['true_labels']).mean())
                                        for name, p in LM.candidate_perms(len(lab_df), 42)}
    print('join', summ['join_discrimination_wk17'], flush=True)

    # 4. panel provenance
    from precision_isolation_ablation import load_week, entropy_rows, build_reference
    from isolation_estimator_variants import build_estimators, corrected_residual
    c = np.load(G.os.environ['MEDIC_EST_CACHE'])
    wn = list(c['week_nums'].astype(int))
    Rp = c['R_rlls'][wn.index(30)]
    prov = {}
    for name, d in [('new', 'results/inference/cesnet_mm_repro_w16_vanilla'),
                    ('old', 'results/inference_auditfix/week_16_vanilla_bs64')]:
        rt, rp, rs, re, ri = load_week(ROOT / d / 'WEEK-2022-16.npz')
        ref = build_reference(rt, rp, rs, re, ri, 180)
        est = build_estimators(rs, rt, 180, 42)
        t, p, s, e, i = load_week(ROOT / d / 'WEEK-2022-30.npz')
        r = corrected_residual(p, entropy_rows(s), est['rlls'](p, s), ref, 180)
        ok = np.isfinite(r) & np.isfinite(Rp)
        prov[name] = dict(max_abs_diff=float(np.abs(r[ok] - Rp[ok]).max()), n=int(ok.sum()))
    summ['panel_provenance_wk30'] = prov
    print('panel', prov, flush=True)
    json.dump(summ, open(OUT / 'summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
