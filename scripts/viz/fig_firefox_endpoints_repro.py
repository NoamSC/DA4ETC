#!/usr/bin/env python
"""fig:firefox_endpoint -- recall-vs-week, one line per serving endpoint (ASN),
scatter points coloured by that endpoint's share of the week's firefox-settings
traffic (endpoint shares sum to 1 each week). Data: firefox_allyear_emb.npz
(built by firefox_allyear_build.py). Writes paper/figs/ + figs_repro/."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
z=np.load('results/case_studies/firefox_allyear_emb.npz')
wk=z['week'].astype(int); asn=z['asn'].astype(int); cor=z['correct'].astype(float)
weeks=np.array(sorted(set(wk.tolist())))
NAMES={16509:'AWS (AS16509)',3766:'SSC (AS3766)',15169:'Google (AS15169)'}
COL={16509:'#1f77b4',3766:'#d62728',15169:'#2ca02c'}
MARK={16509:'o',3766:'s',15169:'^'}
majors=[a for a in NAMES if (asn==a).sum()>=300]
# small per-endpoint x-offset so overlapping-recall points sit side by side (y untouched)
DX={a:dx for a,dx in zip(majors,np.linspace(-0.18,0.18,len(majors)) if len(majors)>1 else [0.0])}
def per_week(a):
    rec=np.full(len(weeks),np.nan); shr=np.full(len(weeks),np.nan); n=np.zeros(len(weeks),int)
    for i,w in enumerate(weeks):
        mw=wk==w; me=mw&(asn==a); n[i]=me.sum()
        if mw.sum()>0: shr[i]=me.sum()/mw.sum()
        if me.sum()>=15: rec[i]=cor[me].mean()
    return rec,shr,n
fig,ax=plt.subplots(figsize=(8.5,5)); cmap=plt.cm.plasma
for a in majors:
    rec,shr,n=per_week(a); ok=np.isfinite(rec)
    xo=weeks[ok]+DX[a]
    ax.plot(xo,rec[ok],'-',color=COL[a],lw=1.6,alpha=0.55,zorder=2)
    sc=ax.scatter(xo,rec[ok],c=shr[ok],cmap=cmap,vmin=0,vmax=1,s=70,marker=MARK[a],
                  edgecolor=COL[a],linewidth=1.6,zorder=4)
cb=fig.colorbar(sc,ax=ax); cb.set_label('relative traffic share that week (endpoints sum to 1)')
ax.axvline(43,color='gray',ls=':',lw=1); ax.text(43.2,0.05,'wk43',color='gray',fontsize=8)
ax.set_xlabel('week'); ax.set_ylabel('recall on firefox-settings (frozen Week-16 model)')
ax.set_ylim(-0.03,1.03); ax.set_xlim(15,53); ax.grid(alpha=0.25)
ax.legend(handles=[Line2D([0],[0],color=COL[a],lw=2,marker=MARK[a],mfc='white',mec=COL[a],
          label=NAMES[a]) for a in majors],loc='center left',fontsize=9,title='serving endpoint')
fig.tight_layout()
for p in ['paper/figs/firefox_endpoint_recall.png','figs_repro/firefox_endpoint_recall.png',
          'figs_repro/firefox_endpoint_recall.pdf']:
    fig.savefig(p,dpi=140)
print('saved')
