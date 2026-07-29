#!/usr/bin/env python
"""tab:maint ROW 5 -- "Prototype few-shot repair (we tried)" MAINTENANCE CURVE.

A "we tried" NEGATIVE-RESULT row: instead of MEDIC's cold-refit balanced LR head
+ RLLS prior correction, the repair head is a plain NEAREST-CLASS-MEAN (NCM /
prototype) classifier fit on the SAME accumulating paid bank. This is the
prototype few-shot-DA idea (li2025revisiting): recompute per-class prototypes
from a few post-drift shots and classify by nearest prototype. Low/poor F1 is
expected -- the prototype head loses the joint all-180 macro-F1 (poaching trap).

Protocol -- IDENTICAL to medic_fullrlls_maintenance.py so the number is directly
comparable to the other tab:maint rows:
  * repair_core.build_context() -> the SAME BBSE monitor panel, the SAME
    historical bank, the SAME per-week eval_split (held-out current-week shots)
    and the SAME forward weeks 17..52 (FQ = weeks 41..52).
  * repair_core.prep_targeted() -> the SAME accumulating MEDIC paid bank
    (source rows capped at HEAD_CAP/app + K paid shots per previously-flagged
    (class,week) + current-week held shots).  K=2 => ~5,018 paid shots over the
    year == the paper's ~5k label budget for this row (2509 flagged app-weeks).
  * all-180 macro-F1 (jr.macro_f1_all) on the IDENTICAL held-out eval mask.
  * Gap-closed vs the SAME static (deployed frozen argmax P2) and weekly-retrain
    oracle curves the MEDIC json reports (read from the medic json so the
    baselines are bit-identical, no re-derivation).

CPU-only (operates on cached embeddings). Run via SLURM cpu-killable.

The caller MUST export REPAIR_INF_DIR / JR_REF_WEEK / JR_PANEL / JR_THR /
MEDIC_EST_CACHE / REPAIR_LABEL_MAP before this imports (the slurm does).

OUT: results/critics_repro/prototype_fewshot_maintenance_w16_repro.json
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

os.environ.setdefault('REPAIR_INF_DIR',
                      str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')

import repair_core as rc                       # noqa: E402
import joint_repair_allflagged as jr           # noqa: E402
from osr_methods import ncm_argmin             # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
ALL = np.arange(N)


def ncm_predict_head(Xb, yb, X_eval):
    """Nearest-class-mean prototype head: one Euclidean centroid per class present
    in the bank, classify eval by nearest centroid. (No covariance, no prior --
    the plain prototype few-shot-DA head.)"""
    Xb = np.ascontiguousarray(Xb, dtype=np.float64)
    X_eval = np.ascontiguousarray(X_eval, dtype=np.float64)
    means = np.full((N, Xb.shape[1]), np.nan)
    for cc in np.unique(yb):
        means[cc] = Xb[yb == cc].mean(0)
    valid = ~np.isnan(means[:, 0])
    return ncm_argmin(X_eval, means, valid)


def proto_worker(payload):
    """payload = (w, Xb, yb, X_eval, y_eval, extra) from repair_core.prep_targeted."""
    w, Xb, yb, X_eval, y_eval, extra = payload
    pred = ncm_predict_head(Xb, yb, X_eval)
    return w, float(jr.macro_f1_all(y_eval, pred, ALL))


def load_baselines(tag):
    """Read the static (deployed) + retrain-oracle curves from the MEDIC json so
    gap-closed uses BYTE-IDENTICAL baselines. On the new (repro) backbone the
    canonical MEDIC curve lives in ..._{tag}_repro.json (results/critics/), which
    is preferred; the old-backbone ..._{tag}.json is the fallback. Overridable via
    MEDIC_BASELINE_JSON so a caller can pin an exact baseline file."""
    env = os.environ.get('MEDIC_BASELINE_JSON')
    if env:
        p = Path(env)
    else:
        repro = ROOT / f'results/critics/medic_fullrlls_maintenance_{tag}_repro.json'
        old = ROOT / f'results/critics/medic_fullrlls_maintenance_{tag}.json'
        p = repro if repro.exists() else old
    if not p.exists():
        return None
    d = json.load(open(p))
    pw = d['per_week']
    dep = {int(k): v for k, v in pw.get('deployed', {}).items()}
    ret = {int(k): v for k, v in pw.get('retrain', {}).items()}
    return dep, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='w16')
    ap.add_argument('--K', type=int, default=2,
                    help='paid shots per previously-flagged (class,week). K=2 => '
                         '~5,018 shots over the year == the paper ~5k budget.')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--seed', type=int, default=rc.SEL_SEED)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out_dir',
                    default=str(ROOT / 'results/critics_repro'))
    args = ap.parse_args()

    lo = 17 if REF == 16 else (REF + 1)
    weeks = ([42, 48] if args.quick else list(range(lo, 53)))
    print(f'[cfg] ROW5 prototype few-shot  tag={args.tag} REF={REF} '
          f'THR={rc.THR:.5f} K={args.K} weeks={weeks[0]}..{weeks[-1]} '
          f'panel={jr.PANEL} inf={os.environ["REPAIR_INF_DIR"]}', flush=True)

    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    nflags = sum(len(v) for v in ctx['panel']['flagged_weeks'].values())
    print(f'[flags] total flagged (class,week) = {nflags}  '
          f'(paid-bank budget ~= {nflags * args.K})', flush=True)

    t0 = time.time()
    payloads = [rc.prep_targeted(ctx['panel'], w, ctx['bank_f'], ctx['bank_idx'],
                                 ctx['src_by_class'], K=args.K, seed=args.seed)
                for w in weeks]
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(proto_worker)(p) for p in payloads)
    proto = {w: v for w, v in res}
    print(f'[proto] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

    base = load_baselines(args.tag)
    curves = dict(prototype=proto)
    if base is not None:
        dep, ret = base
        curves.update(deployed={w: dep[w] for w in weeks if w in dep},
                      retrain={w: ret[w] for w in weeks if w in ret})

    def mean_over(cur, sel):
        v = [cur[w] for w in sel if w in cur]
        return float(np.mean(v)) if v else float('nan')

    fq_weeks = [w for w in weeks if w >= FQ]
    summary = {k: dict(final_quarter=mean_over(c, fq_weeks),
                       whole=mean_over(c, weeks)) for k, c in curves.items()}

    gap = {}
    if base is not None:
        for scope in ('whole', 'final_quarter'):
            st = summary['deployed'][scope]; rt = summary['retrain'][scope]
            m = summary['prototype'][scope]
            gap[scope] = (float((m - st) / (rt - st)) if np.isfinite(rt - st)
                          and (rt - st) != 0 else float('nan'))

    out = dict(row='tab:maint ROW5 Prototype few-shot repair (we tried)',
               method='prototype_ncm_head_on_medic_paid_bank',
               tag=args.tag, reference_week=int(REF), thr=float(rc.THR),
               K=int(args.K), seed=int(args.seed),
               n_flags=int(nflags), budget_paid_shots_approx=int(nflags * args.K),
               weeks=weeks, fq_start=FQ,
               config=dict(inference_dir=os.environ['REPAIR_INF_DIR'],
                           panel=jr.PANEL,
                           protocol='IDENTICAL to medic_fullrlls_maintenance.py '
                                    '(repair_core paid bank + eval_split), NCM '
                                    'prototype head instead of LR+RLLS; all-180 '
                                    'macro-F1; baselines read from the medic json'),
               per_week={k: {str(w): c[w] for w in weeks if w in c}
                         for k, c in curves.items()},
               summary=summary, gap_closed=gap)
    out_base = Path(args.out_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    outp = out_base / f'prototype_fewshot_maintenance_{args.tag}_repro.json'
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== ROW5 prototype few-shot: whole / FQ macro-F1 ====')
    for k in ('deployed', 'prototype', 'retrain'):
        if k in summary:
            print(f'  {k:10s} whole {summary[k]["whole"]:.4f}  '
                  f'FQ {summary[k]["final_quarter"]:.4f}')
    if gap:
        print(f'  gap-closed  whole {gap["whole"]*100:+.0f}%  '
              f'FQ {gap["final_quarter"]*100:+.0f}%')
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
