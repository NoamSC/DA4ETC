#!/usr/bin/env python
"""tab:maint ROW 4 -- "Open-set--triggered repair (we tried)" MAINTENANCE CURVE.

A "we tried" NEGATIVE-RESULT row. The TRIGGER is an off-the-shelf OPEN-SET score
(scheirer2013openset family), not our BBSE monitor: each forward week we compute
the MaxLogit open-set residual per predicted-application region on the frozen
embedder (osr_methods.osr_scores_per_class -> 'maxlogit'), flag the regions whose
open-set score has risen most vs the reference week, and apply few-shot PROTOTYPE
(NCM) repair ONLY to the flagged applications. Everything downstream of the
trigger is identical to ROW 5 (prototype_fewshot_maintenance.py) so the two
"we tried" rows differ ONLY in WHERE the detector fires.

Protocol -- matched to medic_fullrlls_maintenance.py so the number is comparable:
  * The OSR flag panel is CALIBRATED to fire the SAME total number of
    (class,week) flags as the shipped BBSE panel (the build_rlls_panel trick in
    medic_fullrlls_maintenance.py): a single global threshold on the maxlogit
    residual chosen so #OSR-flags == #BBSE-flags. This holds the label budget
    fixed (K=2 => ~5k paid shots == paper ~5k) across rows, so the only variable
    is detector QUALITY, not spend.
  * We then swap the OSR flag panel into repair_core (panel['R']=maxlogit
    residual, panel['Nt']=BBSE Ntrue present-gate, THR=repair_core.THR after the
    shift) and reuse repair_core.build_context / prep_targeted / eval_split
    UNCHANGED -> the SAME historical bank, the SAME accumulating paid bank
    (source cap + K paid shots per previously-OSR-flagged (class,week) +
    current-week held shots), the SAME forward weeks 17..52, the SAME held-out
    all-180 macro-F1 eval mask.
  * NCM prototype repair head (identical to ROW 5).
  * Gap-closed vs the SAME static (deployed) + weekly-retrain oracle curves the
    MEDIC json reports (read from that json; no re-derivation).

CPU-only. Run via SLURM cpu-killable.

The caller MUST export REPAIR_INF_DIR / JR_REF_WEEK / JR_PANEL / JR_THR /
REPAIR_LABEL_MAP / OSR_CHECKPOINT before this imports (the slurm does).

OUT: results/critics_repro/openset_triggered_maintenance_w16_repro.json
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
from joblib import Parallel, delayed           # noqa: E402

# osr_methods + its shared machinery (verbatim OSR reference / maxlogit residual).
import osr_methods as OSR                       # noqa: E402
from precision_isolation_ablation import (      # noqa: E402
    load_feature_importance, load_week as osr_load_week, build_reference)
from ood_baseline_detector import (             # noqa: E402
    load_classifier_head, logits_from_emb)
from prototype_fewshot_maintenance import (     # noqa: E402
    ncm_predict_head, load_baselines)

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN
ALL = np.arange(N)


# --------------------------------------------------------------------------- #
# Build the per-(week,class) MaxLogit OPEN-SET residual across forward weeks,
# then calibrate a single threshold so #OSR-flags == match_count (BBSE count).
# Reuses osr_methods.build_osr_reference + osr_scores_per_class verbatim.
# --------------------------------------------------------------------------- #
def build_osr_panel(inference_dir, checkpoint, bbse_panel, match_count):
    files = sorted(Path(inference_dir).glob('WEEK-2022-*.npz'),
                   key=lambda p: int(p.stem.split('-')[-1]))
    wn_of = lambda p: int(p.stem.split('-')[-1])
    ref_file = next(p for p in files if wn_of(p) == REF)

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = osr_load_week(ref_file)
    num_classes = ref_soft.shape[1]; emb_dim = ref_emb.shape[1]
    feat_imp = load_feature_importance(checkpoint, num_classes, emb_dim)
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx,
                          num_classes)
    W, b = load_classifier_head(checkpoint, num_classes, emb_dim)
    ref_logits = logits_from_emb(ref_emb, W, b)
    refstats = OSR.build_osr_reference(ref, ref_pred, ref_true, ref_emb, ref_eidx,
                                       ref_logits, num_classes)
    print('[osr] reference built; scoring forward weeks ...', flush=True)

    fwd = [p for p in files if wn_of(p) > REF]
    week_nums = []
    Rrows = []                                    # maxlogit residual per class
    for p in fwd:
        wn = wn_of(p)
        true, pred, soft, emb, eidx = osr_load_week(p)
        pred_emb = pred[eidx]
        logits = logits_from_emb(emb, W, b)
        osr = OSR.osr_scores_per_class(pred_emb, emb, logits, num_classes,
                                       ref, refstats)
        Rrows.append(osr['maxlogit'])             # NaN where region < N_MIN_EMB
        week_nums.append(wn)
    week_nums = np.array(week_nums)
    R = np.vstack(Rrows)                           # [W, N] maxlogit residual
    row_of = {int(week_nums[i]): i for i in range(len(week_nums))}

    # Ntrue present-gate borrowed from the BBSE panel (same present convention).
    Nt = np.zeros_like(R)
    for i, w in enumerate(week_nums):
        if int(w) in bbse_panel['row_of']:
            Nt[i] = bbse_panel['Nt'][bbse_panel['row_of'][int(w)]]

    fwd_w = sorted(int(w) for w in week_nums)
    cands = [R[row_of[w], cc] for w in fwd_w for cc in range(N)
             if Nt[row_of[w], cc] >= NMIN and np.isfinite(R[row_of[w], cc])]
    cands.sort(reverse=True)
    thr = cands[min(match_count, len(cands)) - 1]
    # is_flagged: R_shift > THR  <=>  maxlogit_resid > thr  (NaNs stay < THR)
    Rsh = np.where(np.isfinite(R), R - thr + THR, -np.inf)
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd_w)
    panel['flagged_weeks'] = {cc: [w for w in fwd_w if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    n = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, n, float(thr)


def proto_worker(payload):
    w, Xb, yb, X_eval, y_eval, extra = payload
    pred = ncm_predict_head(Xb, yb, X_eval)
    return w, float(jr.macro_f1_all(y_eval, pred, ALL))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='w16')
    ap.add_argument('--K', type=int, default=2)
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--seed', type=int, default=rc.SEL_SEED)
    ap.add_argument('--checkpoint',
                    default=os.environ.get('OSR_CHECKPOINT', str(
                        ROOT / 'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/'
                               'weights/best_model.pth')))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out_dir', default=str(ROOT / 'results/critics_repro'))
    args = ap.parse_args()

    lo = 17 if REF == 16 else (REF + 1)
    weeks = ([42, 48] if args.quick else list(range(lo, 53)))
    inf_dir = os.environ['REPAIR_INF_DIR']
    print(f'[cfg] ROW4 open-set-triggered  tag={args.tag} REF={REF} K={args.K} '
          f'weeks={weeks[0]}..{weeks[-1]} inf={inf_dir} ckpt={args.checkpoint}',
          flush=True)

    # BBSE flag count == budget anchor (same match trick as MEDIC's RLLS panel).
    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(v) for v in bbse['flagged_weeks'].values())

    osr_panel, nosr, thr_osr = build_osr_panel(inf_dir, args.checkpoint, bbse,
                                               nbbse)
    print(f'[flags] BBSE={nbbse} OSR(maxlogit)={nosr} thr_osr={thr_osr:.4f}  '
          f'(paid-bank budget ~= {nosr * args.K})', flush=True)

    # Swap the OSR flag panel into repair_core's context; everything else is the
    # IDENTICAL MEDIC bank / eval-split / weeks. prep_targeted reads panel only
    # for flags, so replacing ctx['panel'] fully retargets the trigger.
    ctx['panel'] = osr_panel

    t0 = time.time()
    payloads = [rc.prep_targeted(osr_panel, w, ctx['bank_f'], ctx['bank_idx'],
                                 ctx['src_by_class'], K=args.K, seed=args.seed)
                for w in weeks]
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(proto_worker)(p) for p in payloads)
    osr_curve = {w: v for w, v in res}
    print(f'[osr-repair] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

    base = load_baselines(args.tag)
    curves = dict(openset=osr_curve)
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
            m = summary['openset'][scope]
            gap[scope] = (float((m - st) / (rt - st)) if np.isfinite(rt - st)
                          and (rt - st) != 0 else float('nan'))

    out = dict(row='tab:maint ROW4 Open-set--triggered repair (we tried)',
               method='maxlogit_openset_trigger + ncm_prototype_repair',
               tag=args.tag, reference_week=int(REF), thr=float(THR),
               thr_osr=float(thr_osr), K=int(args.K), seed=int(args.seed),
               n_flags_bbse=int(nbbse), n_flags_osr=int(nosr),
               budget_paid_shots_approx=int(nosr * args.K),
               weeks=weeks, fq_start=FQ,
               config=dict(inference_dir=inf_dir, checkpoint=args.checkpoint,
                           bbse_panel=jr.PANEL,
                           protocol='OSR maxlogit residual trigger (count-'
                                    'calibrated to BBSE flag count for budget '
                                    'parity) + repair_core paid bank + NCM '
                                    'prototype head; all-180 macro-F1; baselines '
                                    'read from the medic json'),
               per_week={k: {str(w): c[w] for w in weeks if w in c}
                         for k, c in curves.items()},
               summary=summary, gap_closed=gap)
    out_base = Path(args.out_dir); out_base.mkdir(parents=True, exist_ok=True)
    outp = out_base / f'openset_triggered_maintenance_{args.tag}_repro.json'
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== ROW4 open-set-triggered: whole / FQ macro-F1 ====')
    for k in ('deployed', 'openset', 'retrain'):
        if k in summary:
            print(f'  {k:10s} whole {summary[k]["whole"]:.4f}  '
                  f'FQ {summary[k]["final_quarter"]:.4f}')
    if gap:
        print(f'  gap-closed  whole {gap["whole"]*100:+.0f}%  '
              f'FQ {gap["final_quarter"]*100:+.0f}%')
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
