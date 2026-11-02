#!/usr/bin/env python
"""Reproduce the EXACT eval sets behind medic_softmax_K5degraded_wide.npz and dump,
per week, the ROW INDEX into emb_e = F.load_week_embeddings(w) (== the static-sub
order) that each surviving eval flow occupies.  This lets the per-app flip harness
pair static_pred with medic_pred/wide_pred PER FLOW (static_sub[idx]).

We do NOT need to refit any LR head here (the served-prediction pairing only needs
the eval-row identity), so we just reproduce prep_targeted / FP.prep's `held` mask.

Output: results/critics_repro/flip/perapp/medic_eval_idx.npz
  keys per week w:  medic_idx_{w}, flat_idx_{w}  (int32 row-indices into emb_e)
Verification: emb_e[medic_idx].labels must equal stored medic_true_{w}, and
              emb_e[flat_idx].labels must equal stored flat_true_{w}.
"""
import os, sys, json
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/scratch'))

os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))
os.environ.setdefault('RETRAIN_DIR', 'results/inference_repro/weekly_retrain_diagonal')

import warnings; warnings.filterwarnings('ignore')
import numpy as np
import repair_core as rc
import medic_fullrlls_maintenance as MF
import joint_repair_allflagged as jr
import tau0p22_K2_ablation_repro as AB
import flat_bbse_repair as FB
import flat_perapp_repair as FP

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
TAU = 0.22; K = 5
WEEKS = list(range(17, 53))
OUT = ROOT / 'results/critics_repro/flip/perapp/medic_eval_idx.npz'
MEDIC_NPZ = ROOT / 'results/critics_repro/flip/perapp/medic_softmax_K5degraded_wide.npz'


def eval_split_idx(panel, w, K, seed):
    """Return row-indices into emb_e that SURVIVE eval (prep_targeted held mask)."""
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K=K, seed=seed)
    return np.where(~held)[0].astype(np.int32), lab_e


def main():
    print('[ctx] building narrow context ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)
    bpanel, nbm, bthr = AB.build_bbse_countmatched_panel(bbse, nrlls)

    dump = {}
    # ---- NARROW: prep_targeted uses bpanel (BBSE-countmatched) held mask -------
    for w in WEEKS:
        idx, lab_e = eval_split_idx(bpanel, w, K, rc.SEL_SEED)
        dump[f'medic_idx_{w}'] = idx

    # ---- WIDE: FP.prep held mask (random-buy budget) --------------------------
    allw = sorted(set([REF] + list(range(REF, 53))))
    cache = FP.build_cache(allw)
    pred_by_week = {w: FB.frozen_preds(w) for w in allw}
    true_ref = cache[REF][1]; pred_ref = pred_by_week[REF]
    pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
    buy_fn = FB.make_bbse_buy(pi_bbse, True, pred_by_week)
    for w in WEEKS:
        emb_e, lab_e = cache[w]
        # replicate FP.prep current-week held mask exactly
        buy = buy_fn(cache, w, FB.BUDGET, FB.SEL_SEED)
        held = np.zeros(len(emb_e), bool); held[buy] = True
        dump[f'flat_idx_{w}'] = np.where(~held)[0].astype(np.int32)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, weeks=np.array(WEEKS), **dump)

    # ---- VERIFY against stored medic_true / flat_true -------------------------
    import few_shot_repair_loop as F
    md = np.load(MEDIC_NPZ)
    report = {'out': str(OUT), 'weeks': {}}
    ok = True
    for w in WEEKS:
        emb_e, lab_e = F.load_week_embeddings(w)
        mi = dump[f'medic_idx_{w}']; fi = dump[f'flat_idx_{w}']
        mlab = lab_e[mi]; flab = lab_e[fi]
        mtrue = md[f'medic_true_{w}']; ftrue = md[f'flat_true_{w}']
        m_ok = (len(mlab) == len(mtrue)) and np.array_equal(mlab, mtrue)
        f_ok = (len(flab) == len(ftrue)) and np.array_equal(flab, ftrue)
        ok = ok and m_ok and f_ok
        report['weeks'][str(w)] = dict(
            medic_n=int(len(mi)), medic_stored=int(len(mtrue)), medic_match=bool(m_ok),
            flat_n=int(len(fi)), flat_stored=int(len(ftrue)), flat_match=bool(f_ok))
    report['all_ok'] = bool(ok)
    json.dump(report, open(ROOT / 'results/critics_repro/flip/perapp/medic_eval_idx_verify.json', 'w'), indent=2)
    print(f'[verify] all weeks pair-match = {ok}')
    bad = [w for w in WEEKS if not (report['weeks'][str(w)]['medic_match'] and report['weeks'][str(w)]['flat_match'])]
    print('[verify] bad weeks:', bad)
    print(f'[npz] -> {OUT}')


if __name__ == '__main__':
    main()
