#!/usr/bin/env python
# Sources: critic B numbers (results/critics/B_methodology.md: tau clean-split), labeling-cost
# artifacts (results/labeling_cost/*.json: ours_K50 / upperbound), head budgets (flag matrices).
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
# (a) threshold honesty (B#1)
ax=axes[0]
labels=['recall','healthy-class\nfalse-alarm rate']
insample=[0.782,0.049]; causal=[0.75,0.14]
x=np.arange(2); w=0.36
ax.bar(x-w/2,insample,w,color='#2980b9',label='calibrated on full year (paper)')
ax.bar(x+w/2,causal,w,color='#e67e22',label='calibrated on first 12 wk (deployable)')
for i,(a,b) in enumerate(zip(insample,causal)):
    ax.text(i-w/2,a+0.01,f'{a:.2f}',ha='center',fontsize=9); ax.text(i+w/2,b+0.01,f'{b:.2f}',ha='center',fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,0.9)
ax.set_title('(a) Monitor threshold: in-sample vs causal calibration\n(recall holds; false alarms triple — cost is labels only)',fontsize=9.5)
ax.legend(fontsize=8); ax.grid(axis='y',alpha=0.3)
# (b) budget honesty (B#3/C#1), log scale
ax=axes[1]
names=['prototype repair\n(per episode, W16)','prototype repair\n(every flagged cell)','head K=10\n(per flagged wk, W16)','head K=10\n(every flagged cell, W1)','global retrain\n2x/yr','weekly retrain']
vals=[24579,142952,19776,318879,16_560_000,430_000_000]
cols=['#27ae60','#1e8449','#2980b9','#1a5276','#7f8c8d','#424949']
ax.bar(range(len(vals)),vals,color=cols)
for i,v in enumerate(vals): ax.text(i,v*1.25,f'{v:,}',ha='center',fontsize=7.5)
ax.set_yscale('log'); ax.set_ylim(1e4,2e9)
ax.axhline(8_280_000,color='red',ls='--',lw=1); ax.text(0.1,9.5e6,'one full retrain (8.28M labels)',fontsize=8,color='red')
ax.set_xticks(range(len(names))); ax.set_xticklabels(names,fontsize=7)
ax.set_ylabel('labels / year (log)'); ax.set_title('(b) Label budgets under every accounting\n(the orders-of-magnitude contrast is accounting-invariant)',fontsize=9.5)
ax.grid(axis='y',alpha=0.3)
plt.tight_layout(); plt.savefig('figs/critics/fig_honesty_panels.png',dpi=150)
print('saved figs/critics/fig_honesty_panels.png')
