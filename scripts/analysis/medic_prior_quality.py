"""MEDIC + real prior vs MEDIC + BBSE prior, on the CANONICAL (balanced) head, with
the PRIOR-ESTIMATION QUALITY that explains the downstream gap. Per forward week:
  fit the targeted MEDIC head (balanced), then
  - f1_uncorr / f1_real (oracle prior) / f1_bbse (BBSE prior)         [downstream]
  - TV / L1 / cosine between the BBSE-estimated prior and the true eval prior [quality]
Prep in MAIN, fit in WORKERS (small packs) — never pickle the bank to workers.
Output: results/critics/medic_prior_quality.json + figs/critics/fig_medic_prior_quality.png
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

import repair_core as rc
import labelprior_repair as LP          # reuse bbse_target_prior, fit_lr, eval_with_prior, make_week_pack, _prior_from_counts
from joblib import Parallel, delayed
N = rc.N_CLASSES; FQ_START = rc.FQ_START


def tv(p, q):    # total variation
    return 0.5 * float(np.abs(p - q).sum())


def worker(pack, bbse_Xval, bbse_yval, max_iter):
    w = pack['w']; Xb, yb, Xe, ye = pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    pi_true = LP._prior_from_counts(np.bincount(ye, minlength=N))
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)     # canonical MEDIC head
    pi_bbse = LP.bbse_target_prior(clf, bbse_Xval, bbse_yval, Xe, clf.classes_)
    f1_uncorr = LP.eval_with_prior(clf, Xe, ye)
    f1_real   = LP.eval_with_prior(clf, Xe, ye, pi_t=pi_true)      # pi_s=uniform (balanced)
    f1_bbse   = LP.eval_with_prior(clf, Xe, ye, pi_t=pi_bbse)
    # restrict prior comparison to the union support, renormalize
    pt = pi_true / pi_true.sum(); pb = pi_bbse / max(pi_bbse.sum(), 1e-12)
    cos = float(pt @ pb / (np.linalg.norm(pt)*np.linalg.norm(pb) + 1e-12))
    return w, dict(f1_uncorr=f1_uncorr, f1_real=f1_real, f1_bbse=f1_bbse,
                   tv=tv(pt, pb), l1=float(np.abs(pt-pb).sum()), cosine=cos,
                   n_present=int((np.bincount(ye, minlength=N) > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))

    print('[ctx] building bank ...', flush=True)
    ctx = rc.build_context(quick=False)
    src_emb, src_lab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(src_lab), bool)
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    bbse_Xval = src_emb[vm].astype(np.float32); bbse_yval = src_lab[vm].astype(np.int64)

    t0 = time.time()
    packs = [LP.make_week_pack('targeted', w, ctx) for w in weeks]
    print(f'[prep] {len(packs)} packs in {time.time()-t0:.0f}s; fitting ...', flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(worker)(p, bbse_Xval, bbse_yval, args.head_max_iter) for p in packs)
    per = {w: v for w, v in res}

    def fq(key):
        v = [per[w][key] for w in weeks if w >= FQ_START]; return float(np.mean(v)) if v else float('nan')
    summ = {k: fq(k) for k in ['f1_uncorr','f1_bbse','f1_real','tv','l1','cosine']}
    rec = (summ['f1_bbse']-summ['f1_uncorr'])/(summ['f1_real']-summ['f1_uncorr']+1e-9)*100
    summ['bbse_pct_of_oracle'] = rec
    out = dict(weeks=weeks, per_week={str(w): per[w] for w in weeks}, summary=summ,
               note='canonical balanced MEDIC head; pi_s=uniform; real=true eval prior, bbse=BBSE estimate')
    (ROOT/'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT/'results/critics/medic_prior_quality.json','w'), indent=2)
    print('\n== FQ ==', {k: round(v,4) for k,v in summ.items()}, flush=True)

    if not args.quick:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        wk = weeks
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4))
        a1.plot(wk, [per[w]['f1_uncorr'] for w in wk], '-o', color='#888', label='MEDIC (uncorr)')
        a1.plot(wk, [per[w]['f1_bbse'] for w in wk], '-s', color='#c0392b', label='MEDIC + BBSE prior')
        a1.plot(wk, [per[w]['f1_real'] for w in wk], '-^', color='#27ae60', label='MEDIC + real prior')
        a1.axvspan(41,52,color='gold',alpha=0.12)
        a1.set_xlabel('week'); a1.set_ylabel('all-180 macro-F1')
        a1.set_title(f'Balanced MEDIC head: real vs BBSE prior\nBBSE recovers {rec:.0f}% of the oracle gain (FQ)')
        a1.legend(fontsize=9); a1.grid(alpha=0.25)
        a2b = a2.twinx()
        a2.plot(wk, [per[w]['tv'] for w in wk], '-o', color='#8e44ad', label='TV(BBSE prior, true prior)')
        gain_real = [per[w]['f1_real']-per[w]['f1_uncorr'] for w in wk]
        gain_bbse = [per[w]['f1_bbse']-per[w]['f1_uncorr'] for w in wk]
        frac = [ (gb/gr*100 if gr>1e-6 else np.nan) for gb,gr in zip(gain_bbse,gain_real)]
        a2b.plot(wk, frac, '--x', color='#16a085', label='% of oracle gain recovered')
        a2.set_xlabel('week'); a2.set_ylabel('prior TV distance (lower=better est.)', color='#8e44ad')
        a2b.set_ylabel('% oracle gain recovered', color='#16a085')
        a2.set_title('Prior-estimation quality vs recovered gain')
        a2.grid(alpha=0.25)
        l1,lab1=a2.get_legend_handles_labels(); l2,lab2=a2b.get_legend_handles_labels()
        a2.legend(l1+l2, lab1+lab2, fontsize=8.5, loc='upper left')
        fig.suptitle('MEDIC prior correction — real vs BBSE, and why BBSE recovers only part of it', fontsize=12)
        fig.tight_layout(rect=[0,0,1,0.95])
        fig.savefig(ROOT/'figs/critics/fig_medic_prior_quality.png', dpi=140)
        print('wrote figs/critics/fig_medic_prior_quality.png')


if __name__ == '__main__':
    main()
