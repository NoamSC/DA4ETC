"""flat_bbse_repair -- the DEPLOYABLE flat variant.

`flat` (uniform-random-from-the-wild) is NOT applicable in encrypted traffic: you
cannot draw n random labeled flows from the live stream. What you CAN do is estimate
the current-week class distribution with BBSE (from the frozen deployed model's
predictions, unsupervised) and collect a labeled batch whose class proportions match
that estimate (encrypted-traffic ground truth is collected per-application, so you
can request "n_c flows for app c"). This measures that arm.

Per week u:
  pi_bbse(u) = BBSE( C_ref , q_hat_u )   where
    C_ref[i,j] = joint P(pred=i, true=j) on the ref week (frozen preds, subsample),
    q_hat_u[i] = P(pred=i) on week u (frozen preds, subsample),
    solve C w = q ; pi_t(j) = clip(w_j,0) * pi_ref(j) ; normalize  (fallback: q_hat).
  buy: allocate `budget` ∝ pi_bbse(u) across classes (largest-remainder), draw that
  many REAL true-class-c flows from week u (deployable per-app collection). Held out
  of eval, added to the forgetting bank -- otherwise byte-identical to rc.prep_flat
  / flat_perapp_repair (source cap, cold LR head, P2 eval).

Arms:
  flat            reproduce rc.ANCHORS['flat']=0.727 (true proportions; NON-deployable)  [sanity]
  flat_perapp     uniform-per-app proportions (no prior) -- reproduce ~0.666            [sanity]
  flat_bbse       proportions = BBSE ESTIMATE of the true dist (DEPLOYABLE)             [NEW]
  flat_bbse_pred  realistic variant: draw flows PREDICTED-as-c ∝ pi_bbse, keep true
                  labels (confusion-distorted) -- the pred-selection lower bound.       [NEW]

Compare to MEDIC+BBSE (0.697) / MEDIC+RLLS (0.707) / flat+oracle (0.733) from the
label-prior study.

RUN:  python scripts/analysis/flat_bbse_repair.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr
import repair_core as rc
import flat_perapp_repair as FP          # reuse build_cache/_source_from_cache/prep
from joblib import Parallel, delayed

REF_WEEK = rc.REF_WEEK; FQ_START = rc.FQ_START; N = rc.N_CLASSES
BUDGET = rc.BUDGET; HEAD_CAP = rc.HEAD_CAP; SEL_SEED = rc.SEL_SEED; HEAD_SEED = rc.HEAD_SEED


# ---- frozen predictions aligned to the jr subsample (pred_labels[embedding_indices]) ----
def frozen_preds(week):
    z = np.load(os.path.join(INF_DIR, f'WEEK-2022-{week:02d}.npz'))
    return z['pred_labels'][z['embedding_indices']].astype(np.int64)


def bbse_prior(true_ref, pred_ref, pred_u):
    """BBSE estimate of week-u true class distribution (length N)."""
    C = np.zeros((N, N))
    np.add.at(C, (pred_ref, true_ref), 1.0)
    C /= max(len(true_ref), 1)                      # joint P(pred=i,true=j)
    q = np.bincount(pred_u, minlength=N).astype(float) / max(len(pred_u), 1)
    pi_ref = np.bincount(true_ref, minlength=N).astype(float) / max(len(true_ref), 1)
    try:
        w = np.linalg.lstsq(C, q, rcond=1e-3)[0]
    except np.linalg.LinAlgError:
        w = np.zeros(N)
    pi = np.clip(w, 0, None) * pi_ref
    if pi.sum() <= 1e-9:
        pi = q.copy()                                # fallback: naive predicted marginal
    return pi / pi.sum()


def rlls_prior(true_ref, pred_ref, pred_u):
    """RLLS (regularized BBSE) estimate of week-u true class dist (length N).
    Hard-confusion analog of medic_prior_estimators' soft RLLS:
      C_cond[i,j]=P(pred=i|true=j); w=solve(C^T C+lam I, C^T q + lam 1); pi=clip(w)*pi_ref."""
    cnt = np.zeros((N, N))
    np.add.at(cnt, (pred_ref, true_ref), 1.0)           # count(pred=i,true=j)
    col = cnt.sum(0, keepdims=True); col[col == 0] = 1.0
    C = cnt / col                                        # column-conditional P(pred=i|true=j)
    q = np.bincount(pred_u, minlength=N).astype(float) / max(len(pred_u), 1)
    pi_ref = np.bincount(true_ref, minlength=N).astype(float) / max(len(true_ref), 1)
    lam = 0.01 * np.trace(C.T @ C) / N
    try:
        w = np.linalg.solve(C.T @ C + lam * np.eye(N), C.T @ q + lam * np.ones(N))
    except np.linalg.LinAlgError:
        w = np.ones(N)
    pi = np.clip(w, 0, None) * pi_ref
    if pi.sum() <= 1e-9:
        pi = q.copy()
    return pi / pi.sum()


def _alloc(budget, pi, present):
    """largest-remainder allocation of `budget` across classes ∝ pi, only present ones."""
    p = pi.copy(); p[~present] = 0.0
    if p.sum() <= 0:
        return np.zeros(N, int)
    p = p / p.sum()
    exact = p * budget
    n = np.floor(exact).astype(int)
    rem = budget - n.sum()
    if rem > 0:
        order = np.argsort(-(exact - n))
        for c in order[:rem]:
            n[c] += 1
    return n


def make_bbse_buy(pi_by_week, by_pred, pred_by_week):
    def buy(cache, u, budget, sel_seed):
        e_u, l_u = cache[u]
        rng = np.random.default_rng(sel_seed * 100000 + u + (700 if by_pred else 0))
        present = np.bincount(l_u, minlength=N) > 0
        n_c = _alloc(budget, pi_by_week[u], present)
        key = pred_by_week[u] if by_pred else l_u    # select by predicted or true class
        picks = []
        for c in np.where(n_c > 0)[0]:
            ci = np.where(key == c)[0]
            if len(ci) == 0:
                continue
            take = min(n_c[c], len(ci))
            picks.append(ci[rng.choice(len(ci), take, replace=False)])
        return np.concatenate(picks) if picks else np.empty(0, int)
    return buy


def run_arm(name, weeks, cache, buy_fn, n_jobs, head_max_iter):
    t0 = time.time()
    prepped = [FP.prep(cache, w, buy_fn, BUDGET, HEAD_CAP, SEL_SEED, HEAD_SEED) for w in weeks]
    payloads = [pl for pl, _ in prepped]                 # FP.prep returns (payload, nbuy)
    nbuy = {pl[0]: nb for pl, nb in prepped}
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(pl, head_max_iter) for pl in payloads)
    curve = {w: v for w, v, _ in res}
    fqv = float(np.mean([curve[w] for w in weeks if w >= FQ_START]))
    who = float(np.mean([curve[w] for w in weeks]))
    print(f'[{name}] FQ={fqv:.4f} whole={who:.4f} '
          f'buys/wk~{int(np.mean([nbuy[w] for w in weeks]))}', flush=True)
    return curve, fqv, who


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=rc.HEAD_MAX_ITER)
    ap.add_argument('--only', default=None,
                    help='comma list of arm names to run; existing arms in the '
                         'output JSON are preserved')
    args = ap.parse_args()
    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))

    print('[cache] loading weeks + frozen preds ...', flush=True)
    allw = sorted(set([REF_WEEK] + list(range(REF_WEEK, 53))))
    cache = FP.build_cache(allw)
    pred_by_week = {w: frozen_preds(w) for w in allw}
    true_ref = cache[REF_WEEK][1]; pred_ref = pred_by_week[REF_WEEK]
    pi_by_week = {w: bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
    pi_rlls_by_week = {w: rlls_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
    # report estimate quality vs the TRUE per-week distribution (TV / cosine)
    def _quality(piw):
        tv = []; cos = []
        for w in weeks:
            pt = np.bincount(cache[w][1], minlength=N).astype(float); pt /= pt.sum()
            pb = piw[w]
            tv.append(0.5*np.abs(pt-pb).sum()); cos.append(float(pt@pb/(np.linalg.norm(pt)*np.linalg.norm(pb)+1e-12)))
        return float(np.mean(tv)), float(np.mean(cos))
    tvb, cosb = _quality(pi_by_week); tvr, cosr = _quality(pi_rlls_by_week)
    print(f'[bbse-quality] mean TV={tvb:.3f} cosine={cosb:.3f} | [rlls-quality] mean TV={tvr:.3f} cosine={cosr:.3f}', flush=True)
    tv = [tvb]; cos = [cosb]  # keep back-compat for the out dict below

    out = {'protocol': 'P2 all-180 macroF1 CE wk16 vanilla FQ 41-52', 'budget': BUDGET,
           'quick': args.quick, 'bbse_tv_mean': float(np.mean(tv)),
           'bbse_cosine_mean': float(np.mean(cos)),
           'reference': {'flat_true_prior': 0.729, 'flat_perapp_uniform': 0.666,
                         'flat_oracle_prior': 0.733, 'medic_bbse_prior': 0.697,
                         'medic_rlls_prior': 0.707}, 'arms': {}}

    # allocation-ablation arms: proportions FROZEN at the reference-week true
    # distribution (stale source prior -- no current-week estimate at all)
    pi_src = np.bincount(true_ref, minlength=N).astype(float)
    pi_src /= pi_src.sum()
    pi_src_by_week = {w: pi_src for w in allw}

    arms = [('flat', FP._random_buy), ('flat_perapp', FP._perapp_buy),
            ('flat_bbse', make_bbse_buy(pi_by_week, False, pred_by_week)),
            ('flat_bbse_pred', make_bbse_buy(pi_by_week, True, pred_by_week)),
            ('flat_rlls', make_bbse_buy(pi_rlls_by_week, False, pred_by_week)),
            ('flat_rlls_pred', make_bbse_buy(pi_rlls_by_week, True, pred_by_week)),
            ('flat_src', make_bbse_buy(pi_src_by_week, False, pred_by_week)),
            ('flat_src_pred', make_bbse_buy(pi_src_by_week, True, pred_by_week))]
    if args.only:
        keep = set(args.only.split(','))
        arms = [(n, b) for n, b in arms if n in keep]
        # preserve previously computed arms in the output JSON
        prev = ROOT / 'results/critics/flat_bbse_repair.json'
        if prev.exists():
            out['arms'] = json.load(open(prev)).get('arms', {})
    for name, bf in arms:
        curve, fqv, who = run_arm(name, weeks, cache, bf, args.n_jobs, args.head_max_iter)
        out['arms'][name] = {'fq': fqv, 'whole': who,
                             'per_week': {str(w): curve[w] for w in weeks}}
        json.dump(out, open(ROOT/'results/critics/flat_bbse_repair.json', 'w'), indent=2)

    if not args.quick:
        rc.assert_anchor('flat', out['arms']['flat']['fq'], tol=0.015)

    print('\n==== FQ (41-52) all-180 macro-F1 ====')
    print(f'  {"flat (true prior, NON-deployable)":40s} {out["arms"]["flat"]["fq"]:.4f}')
    print(f'  {"flat_bbse (est. prior, DEPLOYABLE)":40s} {out["arms"]["flat_bbse"]["fq"]:.4f}')
    print(f'  {"flat_bbse_pred (pred-selected)":40s} {out["arms"]["flat_bbse_pred"]["fq"]:.4f}')
    print(f'  {"flat_rlls (est. prior, DEPLOYABLE)":40s} {out["arms"]["flat_rlls"]["fq"]:.4f}')
    print(f'  {"flat_rlls_pred (pred-selected)":40s} {out["arms"]["flat_rlls_pred"]["fq"]:.4f}')
    print(f'  {"flat_perapp (uniform, no prior)":40s} {out["arms"]["flat_perapp"]["fq"]:.4f}')
    print(f'  {"[ref] MEDIC+BBSE 0.697 / MEDIC+RLLS 0.707":40s}')
    print(f'[json] -> results/critics/flat_bbse_repair.json')


if __name__ == '__main__':
    main()
