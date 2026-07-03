# flags_v5 = v4 OR recall-tuned residual threshold (decomposition: over-flagging is nearly free)
import numpy as np
z=np.load('figs/isolation_w16/isolation_scores_cache.npz',allow_pickle=True)
wn=z['week_nums']; fwd=wn>16; R=z['R_corr'][fwd]; Nt=z['Ntrue'][fwd]; f1ref=z['f1_ref']
pres=(Nt>=30)&np.isfinite(f1ref)[None,:]&(f1ref[None,:]>0)
v4=np.load('results/detection_round2/flags_v4_week16.npz'); F=v4['flags']; weeks=v4['weeks']
for thr in [0.05,0.10,0.15]:
    f5=F | (pres & (R>thr))
    drop=f1ref[None,:]-z['F1_true'][fwd]; deg=pres&(drop>0.15); heal=pres&(drop<=0.05)
    print(f"thr={thr}: recall {(f5&deg).sum()/deg.sum():.3f} bleed {(f5&heal).sum()/heal.sum():.3f} flags {int(f5.sum())}")
    if thr==0.10: np.savez('results/detection_round2/flags_v5_week16.npz', flags=f5, weeks=weeks)
print('saved flags_v5 (thr 0.10)')
