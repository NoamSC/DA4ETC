import json, re, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def parse_log(pat):
    fs=sorted(glob.glob(pat)); A={}
    if fs:
        for line in open(fs[-1]):
            m=re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)',line)
            if m: A[int(m.group(1))]=float(m.group(3))
    return A

def panel_data(cache,ref):
    z=np.load(cache,allow_pickle=True); wn=z['week_nums']; fwd=wn>ref
    F1t=z['F1_true'][fwd]; Nt=z['Ntrue'][fwd]; f1ref=z['f1_ref']; Rc=z['R_corr'][fwd]
    pres=(Nt>=30)&np.isfinite(f1ref)[None,:]&(f1ref[None,:]>0)
    weeks=[int(x) for x in wn[fwd]]
    return weeks,F1t,pres,f1ref,Rc

def frozen_curve(weeks,F1t,pres):
    return {w:float(np.nanmean(F1t[t][pres[t]])) for t,w in enumerate(weeks)}

def repair_maps(path,name2idx):
    H=json.load(open(path)).get('repaired_class_history',{}); wkf={}; mean={}
    for nm,es in H.items():
        i=name2idx.get(nm); 
        if i is None: continue
        vals=[]
        for e in es:
            if e.get('is_false_alarm'): continue
            f=e['after_ncm_f1']; f=f['mean'] if isinstance(f,dict) else f
            wkf[(i,int(e['week']))]=f; vals.append(f)
        if vals: mean[i]=float(np.mean(vals))
    return wkf,mean

def curve_measured_repair(weeks,F1t,pres,f1ref,Rc,thr,wkf):
    out={}
    for t,w in enumerate(weeks):
        F=F1t[t].copy()
        for c in range(180):
            if pres[t,c] and (f1ref[c]-F1t[t,c])>0.15 and Rc[t,c]>thr and (c,w) in wkf:
                F[c]=max(F[c],wkf[(c,w)])
        out[w]=float(np.nanmean(F[pres[t]]))
    return out

def curve_oracle(weeks,F1t,pres,f1ref,Rc,thr,detected_only=True):
    out={}
    for t,w in enumerate(weeks):
        F=F1t[t].copy()
        for c in range(180):
            deg=pres[t,c] and (f1ref[c]-F1t[t,c])>0.15
            if deg and ((Rc[t,c]>thr) if detected_only else True):
                F[c]=max(F[c],f1ref[c])
        out[w]=float(np.nanmean(F[pres[t]]))
    return out


CLIFF_WK=10
def retrain_curve(weeks,froz,peak,period,clean_shape=None,cliff_wk=None):
    """Idealised periodic retrain. clean_shape: (ages,drops) aging profile WITHOUT the
    calendar cliff (from the Week-16 source). A cohort retrained at calendar week r
    decays peak - clean_drop(age); cohorts with r < cliff_wk additionally take the
    cliff drop at CALENDAR week cliff_wk (it is an event, not an aging effect)."""
    fz=[froz[w] for w in weeks]
    if clean_shape is None:
        ages=np.arange(len(weeks)+1); drops=np.concatenate([[0.0],peak-np.array(fz)])
    else:
        ages,drops=clean_shape
    cliff_drop=0.0
    if cliff_wk is not None and cliff_wk in froz:
        pre=[froz[w] for w in weeks if w<cliff_wk]
        post=[froz[w] for w in weeks if cliff_wk<=w<cliff_wk+3]
        if pre and post: cliff_drop=max(0.0,np.mean(pre)-np.mean(post))
    out={}
    for w in weeks:
        last=max([r for r in weeks[::period] if r<=w], default=weeks[0]-1)
        age=min(w-last,int(ages.max()))
        v=peak-float(np.interp(age,ages,drops))
        if cliff_wk is not None and last<cliff_wk<=w:
            v-=cliff_drop           # cohort trained pre-cliff, calendar crossed the cliff
        out[w]=v
    return out

name2idx=json.load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'))
CFG=[('Week-16 source (clean regime)','figs/isolation_w16/isolation_scores_cache.npz',16,0.21595234348064105,
      'results/repair/joint_repair_allflagged_v01/metrics.json',0.829,
      [('v2 head paid K10','logs/*dischead_1_*.out','#27ae60','-','o'),
       ('FULL STACK v5: recall-tuned det + head K10','logs/*discdetv5_637345*.out','#145a32','-','D'),
       ('v2 oracle-bank (ceiling)','logs/*dischead_2_*.out','#2980b9','-','s')]),
     ('Week-1 source (degraded regime)','figs/isolation/isolation_scores_cache.npz',1,0.3536258632788629,
      'results/repair/joint_repair_allflagged_w1_v01/metrics.json',0.771,
      [('v3 head paid K10 routed','logs/*discroute_3_*.out','#27ae60','-','o'),
       ('FULL STACK v5: recall-tuned det + head K10','logs/*discdetv5w1_637549*.out','#145a32','-','D'),
       ('v2 oracle-bank (ceiling)','logs/*dischead_4_*.out','#2980b9','-','s')])]
# clean aging profile from the Week-16 source (no calendar cliff in its window)
_w16,_F,_p,_fr,_=panel_data('figs/isolation_w16/isolation_scores_cache.npz',16)
_fz16=frozen_curve(_w16,_F,_p)
CLEAN_AGES=np.arange(len(_w16)+1)
CLEAN_DROPS=np.concatenate([[0.0],0.829-np.array([_fz16[w] for w in _w16])])
fig,axes=plt.subplots(1,2,figsize=(14,5.6))
for ax,(title,cache,ref,thr,reppath,peak,series) in zip(axes,CFG):
    weeks,F1t,pres,f1ref,Rc=panel_data(cache,ref)
    froz=frozen_curve(weeks,F1t,pres)
    wkf,_=repair_maps(reppath,name2idx)
    meas=curve_measured_repair(weeks,F1t,pres,f1ref,Rc,thr,wkf)
    odet=curve_oracle(weeks,F1t,pres,f1ref,Rc,thr,True)
    operf=curve_oracle(weeks,F1t,pres,f1ref,Rc,thr,False)
    cw=CLIFF_WK if ref==1 else None
    rt1=retrain_curve(weeks,froz,peak,1,(CLEAN_AGES,CLEAN_DROPS),cw); rt8=retrain_curve(weeks,froz,peak,8,(CLEAN_AGES,CLEAN_DROPS),cw)
    ax.plot(weeks,[froz[w] for w in weeks],'-',color='#c0392b',lw=2.2,label='Do nothing (deployed frozen softmax)')
    ax.plot(weeks,[meas[w] for w in weeks],'-',color='#e67e22',lw=1.6,label="Today's repair (monitor+NCM)")
    for name,pat,col,ls,mk in series:
        A=parse_log(pat)
        if not A: continue
        w=sorted(A); ax.plot(w,[A[x] for x in w],ls,marker=mk,ms=3.5,lw=1.8,color=col,label=f'{name} [{len(w)}wk]')
    ax.plot(weeks,[odet[w] for w in weeks],':',color='#8e44ad',lw=1.8,label='Our detection + ORACLE repair (sim)')
    ax.plot(weeks,[operf[w] for w in weeks],'--',color='black',lw=1.5,label='Oracle detection + oracle repair (sim)')
    ax.plot(weeks,[rt1[w] for w in weeks],'--',color='#7f8c8d',lw=1.1,label='Retrain weekly (ideal., 430M lbl/yr)')
    ax.plot(weeks,[rt8[w] for w in weeks],'--',color='#b57edc',lw=1.1,label='Retrain 2-monthly (ideal., 50M)')
    ax.set_title(title,fontsize=11); ax.set_xlabel('Week of 2022'); ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6,loc='lower left',ncol=1)
axes[0].set_ylabel('Catalogue macro-$F_1$ (present classes)')
plt.suptitle('Maintenance strategies, both regimes — measured (solid/markers), simulated oracles (dotted/dashed), idealised retrains (grey/violet)',fontsize=10)
plt.tight_layout(); plt.savefig('figs/repair/fig_grand_comparison.png',dpi=150)
print('saved figs/repair/fig_grand_comparison.png')
