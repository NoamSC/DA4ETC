#!/usr/bin/env python
"""WF (Tor website-fingerprinting) FT-vs-MEDIC budget validation.

Fine-tune the WF day0 SOURCE net on `budget` labelled buys from a forward day,
CLASS-BALANCED (WeightedRandomSampler => uniform training prior, LEAK-FREE, same
fix as the CESNET budget_matched_finetune_bal), then evaluate PRESENT-class
macro-F1 on the held-out eval rows -- identical metric/mask to WF-MEDIC
(wf_ours_repair: N_MIN=30 present classes, buys held out of eval). Lets us check
that full-net FT loses to MEDIC on WF too, across budgets.

Anchors (results/critics/wf_medic_fullrlls.json): per-day deployed vs MEDIC(ours).
  day90 deployed 0.655 -> MEDIC 0.741 (budget ~810);  day150 0.585 -> 0.695 (~1410).

RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/wf_budget_finetune.py --day day90 --budget 810
"""
import sys as _sys, os
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse, json, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, TensorDataset
from models.multimodal_wf import Multimodal_WF
from train_wf_temporal import WFDataset, CACHE, NUM_CLASSES

SRC = _root / 'exps/wf_temporal/day0_source/best_model.pth'
N_MIN = 30            # present-class threshold (wf_ours_repair)


def load_day(split):
    z = np.load(CACHE / f'{split}.npz')
    return z['ppi'].astype(np.float32), z['flowstats'].astype(np.float32), z['y'].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', default='day90')
    ap.add_argument('--budget', type=int, default=810)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(a.seed)

    ppi, flow, y = load_day(a.day)
    n = len(y)
    if a.smoke:                                   # tiny: subsample for a fast load/step check
        keep = rng.choice(n, min(1500, n), replace=False); ppi, flow, y = ppi[keep], flow[keep], y[keep]; n = len(y)
    # buys held out of eval; uniform-random (like CESNET flat buys), balanced at training time
    B = min(a.budget, n // 2)
    buy = rng.choice(n, B, replace=False)
    held = np.zeros(n, bool); held[buy] = True
    evalmask = ~held

    # ---- model from day0 source ----
    ck = torch.load(SRC, map_location='cpu')
    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8, ppi_input_channels=2)
    model.load_state_dict(ck['model'], strict=True); model.to(dev)

    # ---- class-balanced sampler over buys (uniform training prior => leak-free) ----
    yb = y[buy]; cnt = np.bincount(yb, minlength=NUM_CLASSES).astype(float); cnt[cnt == 0] = 1
    w = 1.0 / cnt[yb]
    Xp = torch.from_numpy(ppi[buy]); Xf = torch.from_numpy(flow[buy]); Yb = torch.from_numpy(yb)
    ds = TensorDataset(Xp, Xf, Yb)
    sampler = WeightedRandomSampler(torch.from_numpy(w).double(), num_samples=len(yb), replacement=True)
    loader = DataLoader(ds, batch_size=min(128, len(yb)), sampler=sampler, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); crit = nn.CrossEntropyLoss()
    ep = 1 if a.smoke else a.epochs
    model.train()
    for e in range(ep):
        tl = 0.0
        for xp, xf, yy in loader:
            opt.zero_grad()
            out = model((xp.to(dev), xf.to(dev)))
            loss = crit(out['class_preds'], yy.to(dev)); loss.backward(); opt.step()
            tl += float(loss)
        print(f'[ft] {a.day} B={B} ep{e+1}/{ep} loss={tl/max(1,len(loader)):.4f}', flush=True)

    # ---- eval present-class macro-F1 on held-out rows ----
    model.eval(); te = y[evalmask]; pe = np.empty(len(te), np.int64)
    Xpe = torch.from_numpy(ppi[evalmask]); Xfe = torch.from_numpy(flow[evalmask])
    with torch.no_grad():
        for i in range(0, len(te), 512):
            out = model((Xpe[i:i+512].to(dev), Xfe[i:i+512].to(dev)))
            pe[i:i+512] = out['class_preds'].argmax(1).cpu().numpy()
    present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])
    f1 = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        tm, pm = te == c, pe == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2*tp+fp+fn
        if tm.sum() > 0: f1[c] = 2*tp/d if d > 0 else 0.0
    ft = float(np.nanmean(f1[present]))
    print(f'[RESULT] {a.day} budget={B} FT_present_macroF1={ft:.4f} n_eval={len(te)} n_present={int(present.sum())}', flush=True)
    if not a.smoke:
        out_dir = _root / 'results/critics/wf_ft_sweep'; out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(dict(day=a.day, budget=B, ft_present_macrof1=ft, n_eval=len(te),
                       n_present=int(present.sum()), seed=a.seed, epochs=a.epochs, lr=a.lr),
                  open(out_dir / f'{a.day}_B{B}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
