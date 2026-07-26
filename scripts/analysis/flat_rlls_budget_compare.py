"""Budget-swept comparison: flat∝BBSE-pred vs flat∝RLLS-pred vs MEDIC(RLLS-prior).
All three are DEPLOYABLE (per-app / per-flagged-app collection). We sweep the labeling
budget and plot FQ macro-F1 vs labels/week, so the cost-quality tradeoff is explicit:
- flat_*_pred : buy B flows/week, selected BY PREDICTED class ∝ estimated dist (BBSE/RLLS)
- medic_rlls  : targeted BBSE-flagged K-shot accumulating bank + cold LR + RLLS prior
Reuses flat_bbse_repair (priors + pred-selection buy) and repair_core (targeted bank).
P2 protocol: all-180 macro-F1, week-16 source, FQ 41-52.
RUN: python scripts/analysis/flat_rlls_budget_compare.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
# CE-vanilla inference dir (NOT arcface_snapshot). Force it (plain assignment, not
# setdefault) BEFORE any jr/repair_core/flat_* import, so a stray shell export can't
# point us at the wrong embedder -- exactly the CE dir the other repair scripts use.
os.environ['REPAIR_INF_DIR'] = str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64')
os.environ['JR_REF_WEEK'] = '16'

import repair_core as rc
import flat_perapp_repair as FP
import flat_bbse_repair as FBR
import labelprior_repair as LP
import medic_prior_estimators as PE
from joblib import Parallel, delayed

REF_WEEK = rc.REF_WEEK; FQ_START = rc.FQ_START; N = rc.N_CLASSES
HEAD_CAP = rc.HEAD_CAP; SEL_SEED = rc.SEL_SEED; HEAD_SEED = rc.HEAD_SEED

FLAT_BUDGETS = [90, 300, 900, 2700]
MEDIC_KS = [1, 3, 10, 30, 100]


def medic_fit_eval(payload, Xval, yval, max_iter):
    """Shipped MEDIC-RLLS worker (mirrors rlls_full_medic.worker, anchor 0.707):
    balanced LR head; soft-confusion RLLS prior from PE.estimate_priors on a held-out
    source val set; correction logit += log pi_t^rlls - log pi_s^emp. Only small
    per-week arrays cross into the worker (Xval/yval are the shared source val set)."""
    w, Xb, yb, Xe, ye, extra = payload
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis)


def make_figure(out, fig_path):
    """Cost-quality curve: x=labels/week (log), y=FQ macro-F1, one line per arm,
    horizontal ref at the deployable-flat anchor 0.727."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = {'flat_bbse_pred': ('flat ∝ BBSE-pred', 'o', '#1f77b4'),
             'flat_rlls_pred': ('flat ∝ RLLS-pred', 's', '#2ca02c'),
             'medic_rlls':     ('MEDIC-RLLS (targeted)', '^', '#d62728')}
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name, (label, mk, col) in style.items():
        pts = sorted(out['arms'].get(name, []), key=lambda p: p['labels_per_week'])
        if not pts:
            continue
        xs = [p['labels_per_week'] for p in pts]
        ys = [p['fq'] for p in pts]
        ax.plot(xs, ys, marker=mk, color=col, label=label, lw=1.8, ms=6)
    ax.axhline(0.727, ls='--', color='0.4', lw=1.2,
               label='deployable-flat (0.727)')
    ax.set_xscale('log')
    ax.set_xlabel('labels / week')
    ax.set_ylabel('final-quarter macro-F1 (all-180)')
    ax.set_title('Cost-quality: budget-swept repair (P2, wk16 CE, FQ 41-52)')
    ax.grid(True, which='both', ls=':', alpha=0.4)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    print(f'[fig] -> {fig_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--weeks', type=str, default='',
                    help='comma-sep week override (e.g. 42,48 for a 2-week smoke)')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=rc.HEAD_MAX_ITER)
    args = ap.parse_args()
    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))
    if args.weeks:
        weeks = [int(x) for x in args.weeks.split(',')]
    budgets = [90, 900] if args.quick else FLAT_BUDGETS
    Ks = [1, 10] if args.quick else MEDIC_KS

    print('[cache] flat cache + frozen preds + priors ...', flush=True)
    allw = sorted(set([REF_WEEK] + list(range(REF_WEEK, 53))))
    cache = FP.build_cache(allw)
    preds = {w: FBR.frozen_preds(w) for w in allw}
    true_ref = cache[REF_WEEK][1]; pred_ref = preds[REF_WEEK]
    pi_bbse = {w: FBR.bbse_prior(true_ref, pred_ref, preds[w]) for w in allw}
    pi_rlls = {w: FBR.rlls_prior(true_ref, pred_ref, preds[w]) for w in allw}

    print('[ctx] MEDIC bank ...', flush=True)
    ctx = rc.build_context()
    panel = ctx['panel']; bank_f = ctx['bank_f']; bank_idx = ctx['bank_idx']; src = ctx['src_by_class']
    fw = panel['flagged_weeks']
    flags_per_week = {w: int(sum(1 for c in range(N) if w in fw[c])) for w in weeks}

    # Held-out source val set for the soft-confusion RLLS prior (PE.estimate_priors),
    # built ONCE in main and shipped as small arrays to workers (mirrors
    # rlls_full_medic / labelprior_repair). <=80 rows/app off the ref-week source.
    src_emb, src_lab = ctx['src_emb'], ctx['src_lab']
    _rng = np.random.default_rng(7)
    _vm = np.zeros(len(src_lab), bool)
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        _vm[ii[_rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval = src_emb[_vm].astype(np.float32); yval = src_lab[_vm].astype(np.int64)

    out = {'protocol': 'P2 all-180 macroF1 wk16 FQ41-52', 'quick': args.quick,
           'refs': {'flat_true_prior': 0.729, 'flat_perapp': 0.666,
                    'medic_rlls_K10': 0.707, 'full_rlls': 0.718}, 'arms': {}}

    def flat_sweep(name, piw):
        pts = []
        for B in budgets:
            bf = FBR.make_bbse_buy(piw, True, preds)          # by_pred=True (deployable)
            prepped = [FP.prep(cache, w, bf, B, HEAD_CAP, SEL_SEED, HEAD_SEED) for w in weeks]
            payloads = [pl for pl, _ in prepped]
            nbuy = {pl[0]: nb for pl, nb in prepped}
            res = Parallel(n_jobs=args.n_jobs, backend='loky')(
                delayed(rc.fit_eval_lr)(pl, args.head_max_iter) for pl in payloads)
            curve = {w: v for w, v, _ in res}
            fq = float(np.mean([curve[w] for w in weeks if w >= FQ_START]))
            lw = float(np.mean([nbuy[w] for w in weeks]))
            pts.append({'budget': B, 'labels_per_week': lw, 'fq': fq})
            print(f'[{name} B={B}] labels/wk={lw:.0f} FQ={fq:.4f}', flush=True)
        out['arms'][name] = pts
        json.dump(out, open(ROOT / 'results/critics/flat_rlls_budget_compare.json', 'w'), indent=2)

    flat_sweep('flat_bbse_pred', pi_bbse)
    flat_sweep('flat_rlls_pred', pi_rlls)

    medic_pts = []
    for K in Ks:
        payloads = [rc.prep_targeted(panel, w, bank_f, bank_idx, src, K=K) for w in weeks]
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(medic_fit_eval)(pl, Xval, yval, args.head_max_iter) for pl in payloads)
        curve = {w: f1 for w, f1 in res}
        fq = float(np.mean([curve[w] for w in weeks if w >= FQ_START]))
        lw = float(K * np.mean([flags_per_week[w] for w in weeks]))   # acquisition rate
        medic_pts.append({'K': K, 'labels_per_week': lw, 'fq': fq})
        print(f'[medic_rlls K={K}] labels/wk~{lw:.0f} FQ={fq:.4f}', flush=True)
    out['arms']['medic_rlls'] = medic_pts
    json.dump(out, open(ROOT / 'results/critics/flat_rlls_budget_compare.json', 'w'), indent=2)

    print('\n==== FQ vs labels/week ====')
    for name, pts in out['arms'].items():
        s = ' | '.join(f"{p['labels_per_week']:.0f}L:{p['fq']:.3f}" for p in pts)
        print(f'  {name:16s} {s}')
    print('[json] -> results/critics/flat_rlls_budget_compare.json')
    make_figure(out, ROOT / 'figs/critics/fig_cost_quality_curve.png')


if __name__ == '__main__':
    main()
