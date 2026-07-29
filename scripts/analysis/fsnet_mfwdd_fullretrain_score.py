#!/usr/bin/env python
"""MFWDD FS-Net row as a FULL-RETRAIN-triggered maintenance (not head-refit).

Detector fires at weeks 17 & 21 (unchanged: frozen-source feature-drift signal).
Held forward with real weekly FULL-RETRAIN models: weeks 17-20 use the week-17
model, weeks 21-52 use the week-21 model, each applied to that week's real flows
(diagonal for the fire week itself, forward-chain inference for later weeks).
P2 all-180 macro-F1 on the 10% subsample; whole=17-52, FQ=41-52; gap vs FS-Net
static 0.534 / full-retrain oracle 0.879; per-week resample bootstrap std.
OUT: results/critics_repro/fsnet_mfwdd_fullretrain_row.json
"""
import json, numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
SRC = ROOT/'results/inference/fsnet_source16'
DIAG = ROOT/'results/inference/fsnet_weekly_retrain_diagonal'
CH17 = ROOT/'results/inference/fsnet_mfwdd_chain_m17'
CH21 = ROOT/'results/inference/fsnet_mfwdd_chain_m21'
N=180; WEEKS=list(range(17,53)); FQ=[w for w in WEEKS if w>=41]
S,R = 0.534, 0.879
FIRES=[17,21]

def npz_for(w):
    m = max(f for f in FIRES if f<=w)          # active retrain model
    if w==m: return DIAG/f'WEEK-2022-{w:02d}.npz'      # fire week = diagonal
    return (CH17 if m==17 else CH21)/f'WEEK-2022-{w:02d}.npz'

def week_f1(w):
    p=npz_for(w)
    if not p.exists(): return None
    z=np.load(p); t,pr=z['true_labels'],z['pred_labels']
    zs=np.load(SRC/f'WEEK-2022-{w:02d}.npz'); seidx=zs['embedding_indices']; strue=zs['true_labels']
    if len(t)==len(strue) and np.array_equal(t,strue):
        eidx=z['embedding_indices'] if 'embedding_indices' in z.files else seidx
        t,pr=t[eidx],pr[eidx]
    return float(f1_score(t,pr,labels=list(range(N)),average='macro',zero_division=0))

def main():
    per={w:week_f1(w) for w in WEEKS}
    miss=[w for w in WEEKS if per[w] is None]
    present={w:v for w,v in per.items() if v is not None}
    ww=[w for w in WEEKS if w in present]; fw=[w for w in FQ if w in present]
    whole=np.mean([present[w] for w in ww]); fq=np.mean([present[w] for w in fw])
    rng=np.random.default_rng(0)
    wv=np.array([present[w] for w in ww]); fv=np.array([present[w] for w in fw])
    ws_=np.std([np.mean(rng.choice(wv,len(wv),True)) for _ in range(1000)])
    fs_=np.std([np.mean(rng.choice(fv,len(fv),True)) for _ in range(1000)])
    gap=(fq-S)/(R-S)
    labels=int(round(2*430e6/52))
    out=dict(fires=FIRES,labels=labels,whole=float(whole),whole_std=float(ws_),
             fq=float(fq),fq_std=float(fs_),gap_closed=float(gap),
             anchors=dict(static=S,retrain=R),n_present=len(ww),missing=miss,
             per_week={str(w):present[w] for w in ww})
    json.dump(out,open(ROOT/'results/critics_repro/fsnet_mfwdd_fullretrain_row.json','w'),indent=2)
    print(f"present {len(ww)}/36  missing {miss}")
    print(f"MFWDD FS full-retrain: whole {whole:.3f}+-{ws_:.3f}  FQ {fq:.3f}+-{fs_:.3f}  gap {gap*100:+.0f}%  labels {labels:,}")

if __name__=='__main__': main()
