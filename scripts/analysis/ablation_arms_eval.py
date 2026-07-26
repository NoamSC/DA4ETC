#!/usr/bin/env python
"""Eval the recipe-ablation arms on T+0..T+8 with micro-acc + macro-F1, each under
its own training-time normalization. Skips arms whose best_model.pth is absent, so it
can be re-run as arms finish. Writes results/critics/ablation_arms_eval.json.
"""
import sys, json
from pathlib import Path
_root = Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np, torch
from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.multimodal_cesnet import Multimodal_CESNET

N = 180
ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
FRAC = 0.1
SRC = 1  # all arms trained on week 1

# (label, exp_dir, stats_filename)
ARMS = [
    ('A_clipmask_cosine',    _root/'exps/cesnet_mm_abl_cmsched/WEEK-2022-01',    'normalization_stats_clipmask.npz'),
    ('B_clipmask_lowlr',     _root/'exps/cesnet_mm_abl_cmlowlr/WEEK-2022-01',    'normalization_stats_clipmask.npz'),
    ('C_clipmask_cosine200', _root/'exps/cesnet_mm_abl_cmsched200/WEEK-2022-01', 'normalization_stats_clipmask.npz'),
    ('D_legacy_cosine',      _root/'exps/cesnet_mm_abl_legsched/WEEK-2022-01',   'normalization_stats.npz'),
]

def macro_f1(true, pred, n=N):
    f1 = np.zeros(n)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int((tm & pm).sum()); fp = int((~tm & pm).sum()); fn = int((tm & ~pm).sum())
        d = 2*tp + fp + fn
        f1[c] = 2*tp/d if d > 0 else 0.0
    return float(f1.mean())

def load_model(exp_dir, device):
    cfg = json.load(open(exp_dir / 'config.json'))
    latent = int(cfg.get('MLP_SHARED_SIZE', 600))
    m = Multimodal_CESNET(num_classes=N, flowstats_input_size=44, ppi_input_channels=3,
                          mlp_shared_size=latent,
                          lambda_rgl=cfg['MODEL_PARAMS'].get('lambda_rgl', 0.0),
                          lambda_grl_gamma=cfg['MODEL_PARAMS'].get('lambda_grl_gamma', 10.0)).to(device)
    ck = torch.load(exp_dir / 'weights' / 'best_model.pth', map_location=device, weights_only=False)
    m.load_state_dict(ck['model_state_dict']); m.eval()
    return m, int(ck.get('epoch', -1)), float(ck.get('val_acc', float('nan')))

@torch.no_grad()
def ev(model, week, stats_path, device):
    tp = ROOT / f'WEEK-2022-{week:02d}' / 'test.parquet'
    if not tp.exists():
        return None
    gen = torch.Generator().manual_seed(42)
    ld = create_parquet_loader(parquet_files=[tp], label_mapping=LM, batch_size=256,
                               shuffle=True, num_workers=4, data_sample_frac=FRAC, seed=42,
                               normalization_stats=stats_path, drop_last=False, generator=gen)
    trues, preds = [], []
    for inp, lab in ld:
        inp = [x.to(device) for x in inp] if isinstance(inp, (list, tuple)) else inp.to(device)
        logits = model(inp)['class_preds']
        preds.append(logits.argmax(1).cpu().numpy()); trues.append(lab.numpy())
    t = np.concatenate(trues); p = np.concatenate(preds)
    return {'acc': float((t == p).mean()), 'macro_f1': macro_f1(t, p), 'n': len(t)}

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
LM, nc = load_label_mapping(ROOT); assert nc == N, nc

out = {'protocol': f'week-1 source, T+0..T+8, frac={FRAC}, seed=42, each arm under its own norm stats',
       'paper_reference': 'hynek2024cesnet per-week T+1 96.3% -> T+8 90.5%',
       'shipped_baseline': 'legacy z-score, LR0.003 const: T+0 84.5%, T+1 82.2% (from repro_tplus)',
       'arms': {}}
for label, d, stats in ARMS:
    if not (d/'weights'/'best_model.pth').exists():
        print(f'SKIP {label}: no best_model.pth yet'); continue
    m, ep, vacc = load_model(d, device)
    stats_path = ROOT / stats
    rec = {'best_epoch': ep, 'ckpt_val_acc_pct': vacc, 'stats': stats, 'tk': {}}
    for k in range(0, 9):
        r = ev(m, SRC + k, stats_path, device)
        if r is None: continue
        rec['tk'][f'T+{k}'] = {'week': SRC + k, **r}
        print(f'{label} T+{k} (wk{SRC+k:02d}): micro-acc={r["acc"]*100:.2f}%  macro-F1={r["macro_f1"]:.4f}')
    out['arms'][label] = rec
    print()

op = _root / 'results/critics/ablation_arms_eval.json'
op.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(op, 'w'), indent=2)
print('wrote', op)
