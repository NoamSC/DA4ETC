"""Where does BBSE's prior estimate err, and can 'oversample degraded classes' fix it?
Per FQ week (41-52): fit the canonical balanced MEDIC head; compute true prior pi_true,
BBSE prior pi_bbse, per-class error e(c)=pi_bbse-pi_true. Split by degradation
(oracle: f1_ref-f1_true>0.15; and deployable: MEDIC panel flag). Then test compensations
that boost degraded classes' estimated prior, sweeping the boost, vs the oracle upper bound.
"""
import os, sys, json, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT/'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK','16')
import repair_core as rc
import labelprior_repair as LP
from joblib import Parallel, delayed
N=rc.N_CLASSES; INF=os.environ['REPAIR_INF_DIR']; REF=rc.REF_WEEK
BOOSTS=[1.5,2.0,3.0,5.0]

def pcf1(true,pred):
    f1=np.full(N,np.nan)
    for c in range(N):
        tm=true==c
        if tm.sum()==0: continue
        pm=pred==c; tp=int((tm&pm).sum()); fp=int((~tm&pm).sum()); fn=int((tm&~pm).sum())
        d=2*tp+fp+fn; f1[c]=2*tp/d if d>0 else 0.0
    return f1

def degraded_oracle(w):
    dref=np.load(os.path.join(INF,f'WEEK-2022-{REF:02d}.npz'))
    f1r=pcf1(dref['true_labels'].astype(int),dref['pred_labels'].astype(int))
    d=np.load(os.path.join(INF,f'WEEK-2022-{w:02d}.npz'))
    t=d['true_labels'].astype(int); p=d['pred_labels'].astype(int)
    f1t=pcf1(t,p); nt=np.bincount(t,minlength=N)
    present=(nt>=30)&np.isfinite(f1r)&(f1r>0)
    return set(int(c) for c in np.where(present&((f1r-f1t)>0.15))[0])

def eval_boost(clf,Xe,ye,pi_bbse,deg,boost):
    pc=pi_bbse.copy()
    for c in deg: pc[c]*=boost
    pc=pc/pc.sum()
    return LP.eval_with_prior(clf,Xe,ye,pi_t=pc)

def worker(pack, Xval, yval, panel, deg_oracle):
    w=pack['w']; Xb,yb,Xe,ye=pack['Xb'],pack['yb'],pack['Xe'],pack['ye']
    pi_true=LP._prior_from_counts(np.bincount(ye,minlength=N))
    clf=LP.fit_lr(Xb,yb,balanced=True,max_iter=200)
    pi_bbse=LP.bbse_target_prior(clf,Xval,yval,Xe,clf.classes_)
    pt=pi_true/pi_true.sum(); pb=pi_bbse/max(pi_bbse.sum(),1e-12)
    err=pb-pt
    flagged=set(c for c in range(N) if rc.is_flagged(panel,w,c))
    present=np.bincount(ye,minlength=N)>0
    deg=deg_oracle & set(np.where(present)[0])
    nondeg=set(np.where(present)[0])-deg
    def me(S): return float(np.mean([err[c] for c in S])) if S else float('nan')
    out=dict(w=w,
        f1_uncorr=LP.eval_with_prior(clf,Xe,ye),
        f1_bbse=LP.eval_with_prior(clf,Xe,ye,pi_t=pi_bbse),
        f1_real=LP.eval_with_prior(clf,Xe,ye,pi_t=pi_true),
        err_degraded=me(deg), err_nondeg=me(nondeg),
        # signed: negative err_degraded => BBSE UNDER-estimates degraded classes
        n_deg=len(deg), n_flagged=len(flagged&set(np.where(present)[0])))
    for b in BOOSTS:
        out[f'f1_boostoracle_{b}']=eval_boost(clf,Xe,ye,pi_bbse,deg,b)
        out[f'f1_boostflag_{b}']=eval_boost(clf,Xe,ye,pi_bbse,flagged&set(np.where(present)[0]),b)
    return w,out

def main():
    weeks=list(range(41,53))
    print('[ctx] building bank ...',flush=True)
    ctx=rc.build_context(quick=False); panel=ctx['panel']
    se,sl=ctx['src_emb'],ctx['src_lab']; rng=np.random.default_rng(7); vm=np.zeros(len(sl),bool)
    for cc in np.unique(sl):
        ii=np.where(sl==cc)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
    Xval=se[vm].astype(np.float32); yval=sl[vm].astype(np.int64)
    print('[deg] oracle degradation per week ...',flush=True)
    degs={w:degraded_oracle(w) for w in weeks}
    t0=time.time(); packs=[LP.make_week_pack('targeted',w,ctx) for w in weeks]
    print(f'[prep] {len(packs)} packs {time.time()-t0:.0f}s; fitting...',flush=True)
    res=Parallel(n_jobs=12,backend='loky')(delayed(worker)(p,Xval,yval,panel,degs[p['w']]) for p in packs)
    per={w:v for w,v in res}
    def m(k): return float(np.nanmean([per[w][k] for w in weeks]))
    keys=['f1_uncorr','f1_bbse','f1_real','err_degraded','err_nondeg']+\
         [f'f1_boostoracle_{b}' for b in BOOSTS]+[f'f1_boostflag_{b}' for b in BOOSTS]
    summ={k:m(k) for k in keys}
    json.dump(dict(weeks=weeks,per_week={str(w):per[w] for w in weeks},summary=summ),
              open(ROOT/'results/critics/bbse_prior_error.json','w'),indent=2)
    print('\n==== FQ (41-52) mean ====')
    print(f"  err on DEGRADED classes (pi_bbse - pi_true): {summ['err_degraded']:+.5f}")
    print(f"  err on NON-degraded classes               : {summ['err_nondeg']:+.5f}")
    print(f"  (negative => BBSE UNDER-estimates that group's prior)")
    print(f"  f1 uncorr={summ['f1_uncorr']:.4f}  bbse={summ['f1_bbse']:.4f}  real={summ['f1_real']:.4f}")
    base,bb,real=summ['f1_uncorr'],summ['f1_bbse'],summ['f1_real']
    print(f"  BBSE recovers {(bb-base)/(real-base)*100:.0f}% of oracle gain")
    print('  -- oversample DEGRADED (oracle) --')
    for b in BOOSTS:
        v=summ[f'f1_boostoracle_{b}']; print(f"    boost x{b}: f1={v:.4f}  recovers {(v-base)/(real-base)*100:.0f}%")
    print('  -- oversample FLAGGED (deployable, MEDIC detector) --')
    for b in BOOSTS:
        v=summ[f'f1_boostflag_{b}']; print(f"    boost x{b}: f1={v:.4f}  recovers {(v-base)/(real-base)*100:.0f}%")

if __name__=='__main__': main()
