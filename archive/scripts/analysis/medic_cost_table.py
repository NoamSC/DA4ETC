#!/usr/bin/env python
"""(#6) TWO-REGIME LABELING-COST TABLE (updates the "big table" with MEDIC=full-RLLS).

For each source regime (W1, W16) and each arm
  deployed(frozen) / MEDIC(full-RLLS) / flat(reference) / retrain(weekly oracle):
    - labels/year
    - final-quarter (weeks 41-52) all-180 macro-F1
    - final-quarter micro-accuracy

macro-F1 (FQ) is read from the (#4) maintenance JSONs
  results/critics/medic_fullrlls_maintenance_{w1,w16}.json  (summary.<arm>.final_quarter)
so the two scripts share ONE protocol / ONE number.

FQ accuracy is computed here under the matching convention:
  deployed / retrain -> frozen-inference micro-accuracy on the regime vanilla subsample
                        (same subsample as the P2 macro-F1)
  MEDIC / flat       -> head micro-accuracy on the held-out current-week rows, i.e. the
                        SAME cold LR head + bank + eval split the maintenance macro-F1
                        used (full-RLLS prior for MEDIC, no correction for flat).

labels/year come from the existing cost model (per repo convention):
  deployed -> 0
  MEDIC    -> results/labeling_cost/labeling_cost_per_year{,_w1}.json  ours_K10
  flat     -> BUDGET(=900) buys/week * forward-weeks-per-year (year_scale from that json)
  retrain  -> weekly full retrain = 52 * full_retrain (8.28M labels/model-year, all 180 apps)

OUT: results/critics/medic_cost_table.json + .md
RUN (CPU-only, cpu-killable NO gres). Depends on the two (#4) JSONs existing.
  python scripts/analysis/medic_cost_table.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

REGIMES = {
    'w16': dict(ref=16, inf='results/inference_auditfix/week_16_vanilla_bs64',
                panel='figs/isolation_w16/isolation_scores_cache.npz',
                thr='0.21595234348064105',
                est='figs/isolation_w16/estimator_variants_cache.npz',
                cost='results/labeling_cost/labeling_cost_per_year.json'),
    'w1':  dict(ref=1, inf='results/inference_auditfix/week_1_vanilla_bs64',
                panel='figs/isolation/isolation_scores_cache.npz',
                thr='0.3536258632788629',
                est='figs/isolation/estimator_variants_cache.npz',
                cost='results/labeling_cost/labeling_cost_per_year_w1.json'),
}
import os as _os
RETRAIN_DIR = _os.environ.get('RETRAIN_DIR', 'results/inference/weekly_retrain_diagonal')
FULL_RETRAIN = 46_000 * 180          # 8.28M labels for one all-180 retrain (repo const)
BUDGET = 900                         # flat random buys / week (repair_core.BUDGET)
N = 180


def frozen_micro_acc(dirname, van_dir, weeks):
    """FQ micro-accuracy on the regime vanilla subsample (matches P2 rows)."""
    out = {}
    for w in weeks:
        p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
        vp = ROOT / van_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists() or not vp.exists():
            continue
        v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
        d = np.load(p); t, pr = d['true_labels'], d['pred_labels']
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        out[w] = float(np.mean(t == pr))
    return out


def head_micro_acc(tag, weeks, quick, n_jobs, max_iter):
    """MEDIC(full-RLLS) + flat FQ micro-accuracy via the SAME head/bank/eval-split
    the maintenance macro-F1 used. Imports the maintenance module (env already set)."""
    import medic_fullrlls_maintenance as MM
    import repair_core as rc, labelprior_repair as LP, medic_prior_estimators as PE
    from joblib import Parallel, delayed
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][c]) for c in range(N))
    rpanel, _, _ = MM.build_rlls_panel(bbse, nbbse)
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def medic_acc(pack):
        w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
        clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
        pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
        pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
        S = clf.predict_log_proba(Xe); cls = clf.classes_.astype(int)
        adj = np.log(np.clip(pit[cls], 1e-12, None)) - np.log(np.clip(pis[cls], 1e-12, None))
        pred = cls[np.argmax(S + adj[None, :], axis=1)]
        return w, float(np.mean(pred == ye))

    def flat_acc(pack):
        w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
        clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
        return w, float(np.mean(clf.predict(Xe) == ye))

    mpacks = [MM.pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                          ctx['src_by_class'])) for w in weeks]
    fpacks = [MM.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab']))
              for w in weeks]
    mres = Parallel(n_jobs=n_jobs, backend='loky')(delayed(medic_acc)(p) for p in mpacks)
    fres = Parallel(n_jobs=n_jobs, backend='loky')(delayed(flat_acc)(p) for p in fpacks)
    return {w: v for w, v in mres}, {w: v for w, v in fres}


def run_regime(tag, quick, n_jobs, max_iter):
    cfg = REGIMES[tag]
    # env for repair_core / joint_repair_allflagged (must be set before their import,
    # which happens inside head_micro_acc). We set here and rely on subprocess-free
    # single-regime invocation (main() runs one regime per process).
    os.environ['REPAIR_INF_DIR'] = str(ROOT / cfg['inf'])
    os.environ['JR_REF_WEEK'] = str(cfg['ref'])
    os.environ['JR_PANEL'] = str(ROOT / cfg['panel'])
    os.environ['JR_THR'] = cfg['thr']
    os.environ['MEDIC_EST_CACHE'] = str(ROOT / cfg['est'])

    maint = json.load(open(ROOT / f'results/critics/medic_fullrlls_maintenance_{tag}.json'))
    lo = maint['weeks'][0]; weeks_all = maint['weeks']
    fq_weeks = [w for w in weeks_all if w >= 41]
    if quick:
        fq_weeks = [w for w in weeks_all if w in (42, 48)]

    f1 = {a: maint['summary'][a]['final_quarter'] for a in ('deployed', 'medic', 'flat', 'retrain')}

    dep_acc = frozen_micro_acc(cfg['inf'], cfg['inf'], fq_weeks)
    rt_acc = frozen_micro_acc(RETRAIN_DIR, cfg['inf'], fq_weeks)
    medic_acc, flat_acc = head_micro_acc(tag, fq_weeks, quick, n_jobs, max_iter)
    acc = {'deployed': float(np.mean([dep_acc[w] for w in fq_weeks if w in dep_acc])),
           'retrain': float(np.mean([rt_acc[w] for w in fq_weeks if w in rt_acc])),
           'medic': float(np.mean([medic_acc[w] for w in fq_weeks if w in medic_acc])),
           'flat': float(np.mean([flat_acc[w] for w in fq_weeks if w in flat_acc]))}

    cost = json.load(open(ROOT / cfg['cost']))
    year_scale = cost['config']['year_scale']
    n_fwd = cost['config']['forward_weeks']
    labels = {
        'deployed': 0,
        'medic': int(cost['labels_per_year']['ours_K10']),
        'flat': int(round(BUDGET * n_fwd * year_scale)),   # 900 buys/wk over the year
        'retrain': int(52 * FULL_RETRAIN),                 # weekly all-180 retrain
    }
    return dict(reference_week=cfg['ref'], first_fwd_week=lo, fq_weeks=fq_weeks,
                labels_per_year=labels, fq_macro_f1=f1, fq_accuracy=acc)


def md_table(tables):
    rows = ['# Two-regime labeling-cost table (MEDIC = full-RLLS)', '',
            'FQ = final quarter (weeks 41-52), all-180 macro-F1 / micro-accuracy. '
            'labels/year: deployed=0, MEDIC=ours_K10 (targeted repairs + false-alarm '
            'class-weeks, K=10), flat=900 buys/wk, retrain=weekly all-180 (8.28M/model).', '']
    ARMS = [('deployed', 'Deployed (frozen)'), ('medic', 'MEDIC (full-RLLS)'),
            ('flat', 'Flat (reference)'), ('retrain', 'Retrain weekly (oracle)')]
    for tag, T in tables.items():
        rows += [f"## {tag.upper()} source (WEEK-2022-{T['reference_week']:02d})", '',
                 '| Arm | labels/year | FQ macro-F1 | FQ accuracy |',
                 '|---|---:|---:|---:|']
        for k, name in ARMS:
            rows.append(f"| {name} | {T['labels_per_year'][k]:,} | "
                        f"{T['fq_macro_f1'][k]:.4f} | {T['fq_accuracy'][k]:.4f} |")
        rows.append('')
    return '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    # ONE regime per process: repair_core/joint_repair_allflagged cache REF_WEEK/THR/
    # INF_DIR at import time, so a second regime in-process would keep the first's env.
    # The slurm runs --tag w1 then --tag w16 then --merge.
    ap.add_argument('--tag', choices=['w1', 'w16'])
    ap.add_argument('--merge', action='store_true',
                    help='combine per-tag JSONs into medic_cost_table.{json,md}')
    args = ap.parse_args()
    (ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)

    if args.merge:
        tables = {}
        for tag in ('w1', 'w16'):
            p = ROOT / f'results/critics/medic_cost_table_{tag}.json'
            if p.exists():
                tables[tag] = json.load(open(p))
        json.dump(dict(quick=args.quick, tables=tables),
                  open(ROOT / 'results/critics/medic_cost_table.json', 'w'), indent=2)
        md = md_table(tables)
        open(ROOT / 'results/critics/medic_cost_table.md', 'w').write(md)
        print('\n' + md)
        print('\n[json] -> results/critics/medic_cost_table.json')
        print('[md]   -> results/critics/medic_cost_table.md')
        return

    tag = args.tag
    t0 = time.time()
    print(f'[regime {tag}] ...', flush=True)
    T = run_regime(tag, args.quick, args.n_jobs, args.head_max_iter)
    print(f'[regime {tag}] done {time.time()-t0:.0f}s  '
          f"medic FQ-F1={T['fq_macro_f1']['medic']:.4f} acc={T['fq_accuracy']['medic']:.4f}",
          flush=True)
    json.dump(T, open(ROOT / f'results/critics/medic_cost_table_{tag}.json', 'w'), indent=2)
    print(f'[json] -> results/critics/medic_cost_table_{tag}.json')


if __name__ == '__main__':
    main()
