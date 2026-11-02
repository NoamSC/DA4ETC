#!/usr/bin/env python
"""Validate the GPU repair head (lab_labels_gpu_head.fit_lr_gpu) against the shipped
sklearn head on real lab-labels training sets: 6 weeks x 3 arms, seed 0.

Arms: all-apps equal K=5 (default, plain head) | degraded-apps equal K=5 tau 0.0094
(default, BBSE-prior head) | all-apps equal K=100 (large bank, plain head).
Acceptance (user, 2026-10-23): per-week macro-F1 within 0.003, prediction agreement
>= 99%, final objective <= sklearn's.

  --backend sklearn   (CPU job)  -> validate_gpu/sklearn_<arm>_w<week>.npz
  --backend gpu       (GPU job)  -> validate_gpu/gpu_<arm>_w<week>.npz
  --compare           -> validate_gpu/summary.json
Training/eval assembly is copied line for line from lab_labels_grid.fit_week.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import lab_labels_grid as G                       # noqa: E402
import lab_labels_gpu_head as GH                  # noqa: E402
import numpy as np                                # noqa: E402

OUT = G.BASE / 'validate_gpu'
WEEKS = [20, 28, 36, 41, 46, 52]
D = G.DEFAULT
ARMS = {
    'all_K5': dict(D, tau=None),
    'deg_K5': dict(D, scope='degraded'),
    'all_K100': dict(D, tau=None, K=100),
}


def assemble(w, spec, held):
    Xs, ys = [], []
    for u, r, l in spec:
        Xs.append(np.asarray(G.emb(u)[np.sort(r)] if l is None else G.emb(u)[r]))
        ys.append(G.lab(u)[np.sort(r)] if l is None else l)
    Xb = np.vstack(Xs).astype(np.float64)
    yb = np.concatenate(ys)
    ye_all = G.lab(w)
    em = np.ones(len(ye_all), bool)
    em[held] = False
    Xe = np.asarray(G.emb(w)[np.where(em)[0]], dtype=np.float64)
    return Xb, yb, Xe, ye_all[em]


def run(backend, arms=None):
    import joint_repair_allflagged as jr
    import labelprior_repair as LP
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = G.Ctx(need_gated=False)
    for arm, cfg in ARMS.items():
        if arms and arm not in arms:
            continue
        rec, _ = G.select(ctx, cfg, 0, G.ALL_WEEKS)
        for w in WEEKS:
            f = OUT / f'{backend}_{arm}_w{w}.npz'
            if f.exists():
                continue
            spec, held = G.bank_spec(ctx, cfg, rec, w)
            Xb, yb, Xe, ye = assemble(w, spec, held)
            t0 = time.time()
            clf = (GH.fit_lr_gpu(Xb, yb) if backend == 'gpu'
                   else LP.fit_lr(Xb, yb, balanced=True, max_iter=G.MAXIT))
            t_fit = time.time() - t0
            pred_plain = clf.predict(Xe)
            if G.head_of(cfg) == 'shipped_all':
                pred_final = pred_plain
                f1 = float(jr.macro_f1_all(ye, pred_final, np.arange(G.N)))
            else:
                Xv = np.asarray(G.emb(G.REF)[ctx.val_rows], dtype=np.float64)
                yv = G.lab(G.REF)[ctx.val_rows]
                pis = LP._prior_from_counts(np.bincount(yb, minlength=G.N), eps=1e-6)
                pit = LP.bbse_target_prior(clf, Xv, yv, Xe, clf.classes_.astype(int))
                f1, _, pred_final = LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis,
                                                       return_preds=True)
            obj = GH.sklearn_objective(clf, Xb, yb)
            np.savez_compressed(f, pred_plain=pred_plain, pred_final=pred_final, f1=f1,
                                objective=obj, n_iter=int(clf.n_iter_[0]), t_fit=t_fit,
                                n_rows=len(yb))
            print(f'[{backend}] {arm} w{w} rows={len(yb)} F1={f1:.4f} obj={obj:.6f} '
                  f'iter={int(clf.n_iter_[0])} t={t_fit:.1f}s', flush=True)


def compare():
    rows, ok = [], dict(f1=True, agree=True, loss=True)
    for arm in ARMS:
        for w in WEEKS:
            a = np.load(OUT / f'sklearn_{arm}_w{w}.npz')
            b = np.load(OUT / f'gpu_{arm}_w{w}.npz')
            r = dict(arm=arm, week=w, n_rows=int(a['n_rows']),
                     f1_sklearn=float(a['f1']), f1_gpu=float(b['f1']),
                     d_f1=float(b['f1'] - a['f1']),
                     agree_plain=float((a['pred_plain'] == b['pred_plain']).mean()),
                     agree_final=float((a['pred_final'] == b['pred_final']).mean()),
                     obj_sklearn=float(a['objective']), obj_gpu=float(b['objective']),
                     obj_rel_diff=float((b['objective'] - a['objective']) / a['objective']),
                     iter_sklearn=int(a['n_iter']), iter_gpu=int(b['n_iter']),
                     t_sklearn=float(a['t_fit']), t_gpu=float(b['t_fit']))
            r['pass_f1'] = abs(r['d_f1']) <= 0.003
            r['pass_agree'] = min(r['agree_plain'], r['agree_final']) >= 0.99
            r['pass_loss'] = r['obj_gpu'] <= r['obj_sklearn']
            r['pass_loss_within_1e-9_rel'] = r['obj_rel_diff'] <= 1e-9
            ok['f1'] &= r['pass_f1']
            ok['agree'] &= r['pass_agree']
            ok['loss'] &= r['pass_loss']
            rows.append(r)
            print(f"{arm:9s} w{w} rows={r['n_rows']:7d} F1 sk={r['f1_sklearn']:.4f} gpu={r['f1_gpu']:.4f} "
                  f"dF1={r['d_f1']:+.5f} agree={r['agree_plain']:.4f}/{r['agree_final']:.4f} "
                  f"obj rel={r['obj_rel_diff']:+.2e} iter={r['iter_sklearn']}/{r['iter_gpu']} "
                  f"t={r['t_sklearn']:.0f}s/{r['t_gpu']:.1f}s", flush=True)
    summ = dict(criteria='|dF1|<=0.003, agreement>=0.99 (plain and final), obj_gpu<=obj_sklearn',
                all_pass=ok, n=len(rows), rows=rows,
                max_abs_dF1=max(abs(r['d_f1']) for r in rows),
                min_agree=min(min(r['agree_plain'], r['agree_final']) for r in rows),
                max_obj_rel_diff=max(r['obj_rel_diff'] for r in rows),
                speedup_total=sum(r['t_sklearn'] for r in rows) / sum(r['t_gpu'] for r in rows))
    json.dump(summ, open(OUT / 'summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['sklearn', 'gpu'])
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--arm', default=None, help='comma list; default all arms')
    a = ap.parse_args()
    if a.compare:
        compare()
    else:
        run(a.backend, a.arm.split(',') if a.arm else None)
