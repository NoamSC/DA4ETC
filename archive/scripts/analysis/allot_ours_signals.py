"""
PASS A of the Allot "ours" pipeline (detector v5 + paid-bank weekly LR head).

The saved Allot inference npz keep only top-5 softmax and a 1% embedding
subsample, so the v5 detector signals and the repair bank cannot be built from
them. This script re-runs the FROZEN source model over every window (identical
eval rows: panel label_mapping + data_sample_frac 0.1 + seed 42 -- verified
against the existing inference npz per window) and stores, per window:

  * detector signals: pcnt (predicted-region counts), wk_margin (mean top1-top2
    margin per region), wk_msoft (KxK mean softmax per region), R_corr (the
    BBSE-corrected per-region entropy residual, precision_isolation_ablation
    recipe: N_MIN_REGION=20, rcond=1e-2, cell-entropy expectation), F1_true,
    Ntrue, mean entropy;
  * a labeled sample store: up to --store-per-class rows per TRUE class
    (embeddings fp16 + row indices into the eval order) -- the raw material for
    paid shots / current shots in pass B.

And once, for the reference window (early_eq: window 01; quarter_eq: window 13):
  ref_stats.npz with C, p_ref, cell_H, cell_S, cell_M, ref_region_H, ref_margin,
  ref_msoft, f1_ref, plus the source paid-bank (up to --bank-per-class rows per
  class).

Outputs -> results/allot_maintenance/signals/<panel>/ (skip-existing, atomic).
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import os
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as TF

from data_utils.allot_multimodal_dataloader import create_allot_multimodal_loader
from data_utils.allot_timeline import list_chunks_sorted, make_windows, WINDOW_FRAC
from run_allot_inference import load_allot_model

PANEL_REF = {'early_eq': 1, 'quarter_eq': 13}
N_MIN_REGION = 20   # repo convention (precision_isolation_ablation.py)


def entropy_rows(soft):
    p = np.clip(soft, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def per_class_f1(true, pred, K):
    f1 = np.full(K, np.nan)
    for c in range(K):
        tm = true == c
        if tm.sum() == 0:
            continue
        pm = pred == c
        tp = np.sum(tm & pm)
        d = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        f1[c] = (2 * tp / d) if d > 0 else 0.0
    return f1


def forward_window(model, files, panel_map, norm_stats, args):
    loader = create_allot_multimodal_loader(
        files=[str(f) for f in files], label_mapping=panel_map,
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        data_sample_frac=args.data_sample_frac, seed=args.seed,
        normalization_stats=norm_stats, drop_last=False,
    )
    trues, preds, softs, embs = [], [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = [x.to(args.device) for x in inputs]
            out = model(inputs)
            logits, feats = out['class_preds'], out['features']
            trues.append(labels.numpy())
            preds.append(logits.argmax(1).cpu().numpy())
            softs.append(TF.softmax(logits, 1).cpu().numpy())
            embs.append(feats.cpu().numpy())
    return (np.concatenate(trues).astype(np.int64),
            np.concatenate(preds).astype(np.int64),
            np.concatenate(softs).astype(np.float32),
            np.concatenate(embs).astype(np.float32))


def region_signals(pred, soft, K):
    """pcnt, mean top1-top2 margin per region, KxK mean softmax per region."""
    part = np.partition(soft, K - 2, axis=1)
    marg = part[:, -1] - part[:, -2]
    pcnt = np.bincount(pred, minlength=K)[:K]
    wm = np.full(K, np.nan)
    ms = np.full((K, K), np.nan, dtype=np.float32)
    for c in range(K):
        m = pred == c
        if m.sum() > 0:
            wm[c] = marg[m].mean()
            ms[c] = soft[m].mean(0)
    return pcnt, wm, ms, marg


def build_ref_stats(true, pred, soft, K):
    cm = np.zeros((K, K))
    np.add.at(cm, (true, pred), 1.0)
    row = cm.sum(1, keepdims=True)
    row[row == 0] = 1
    C = cm / row
    C_T_pinv = np.linalg.pinv(C.T, rcond=1e-2)
    p_ref = np.bincount(true, minlength=K).astype(float)
    p_ref /= p_ref.sum()
    H = entropy_rows(soft)
    part = np.partition(soft, K - 2, axis=1)
    marg = part[:, -1] - part[:, -2]
    ref_region_H = np.full(K, np.nan)
    cell_H = np.full((K, K), np.nan)
    cell_M = np.full((K, K), np.nan)
    cell_S = np.full((K, K, K), np.nan, dtype=np.float32)
    for c in range(K):
        m = pred == c
        if m.sum() > 0:
            ref_region_H[c] = H[m].mean()
    pairs = np.unique(np.stack([true, pred], 1), axis=0)
    for k, c in pairs:
        m = (true == k) & (pred == c)
        cell_H[k, c] = H[m].mean()
        cell_M[k, c] = marg[m].mean()
        cell_S[k, c] = soft[m].mean(0)
    return C, C_T_pinv, p_ref, ref_region_H, cell_H, cell_M, cell_S


def r_corr_scores(pred, soft, K, C, C_T_pinv, ref_region_H, cell_H):
    """BBSE-corrected per-region entropy residual (score_arrays recipe)."""
    H = entropy_rows(soft)
    q = np.bincount(pred, minlength=K).astype(float)
    q /= q.sum()
    p_bbse = np.clip(C_T_pinv @ q, 0, None)
    if p_bbse.sum() > 0:
        p_bbse /= p_bbse.sum()
    rc = np.full(K, np.nan)
    for c in range(K):
        m = pred == c
        n = m.sum()
        if n < N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[m].mean()
        mass = p_bbse * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            w = mass[valid] / mass[valid].sum()
            rc[c] = obs - float(np.dot(w, cell_H[valid, c]))
        else:
            rc[c] = obs - ref_region_H[c]
    return rc, H


def sample_store(true, emb, K, per_class, rng):
    """Up to per_class rows per TRUE class: (rows, labels, emb fp16)."""
    rows, labs = [], []
    for c in range(K):
        ci = np.where(true == c)[0]
        if len(ci) == 0:
            continue
        take = ci if len(ci) <= per_class else rng.choice(ci, per_class, replace=False)
        rows.append(np.sort(take))
        labs.append(np.full(len(take), c))
    rows = np.concatenate(rows) if rows else np.array([], int)
    labs = np.concatenate(labs) if labs else np.array([], int)
    return rows, labs, emb[rows].astype(np.float16)


def atomic_savez(path, **kw):
    tmp = str(path) + '.tmp.npz'
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=list(PANEL_REF), required=True)
    ap.add_argument('--out-root', default='results/allot_maintenance/signals')
    ap.add_argument('--window-frac', type=float, default=WINDOW_FRAC)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--store-per-class', type=int, default=60)
    ap.add_argument('--bank-per-class', type=int, default=150)
    args = ap.parse_args()

    # reproducibility across GPU archs (A100 defaults to TF32 matmul)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ref = PANEL_REF[args.panel]
    exp = _root / 'exps/allot_multimodal' / args.panel
    out_dir = _root / args.out_root / args.panel
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_map = {int(k): int(v) for k, v in
                 json.load(open(exp / 'label_mapping.json')).items()}
    K = len(panel_map)
    norm_stats = exp / 'normalization_stats.npz'
    model = load_allot_model(exp, K, args.device)

    windows = make_windows(list_chunks_sorted(), args.window_frac)
    have = sorted(int(p.name[7:9]) for p in (exp / 'inference').glob('window_*.npz'))
    fwd = [w for w in have if w > ref]

    # ---- reference window: stats + source paid bank ----
    ref_path = out_dir / 'ref_stats.npz'
    if ref_path.exists():
        rz = np.load(ref_path, allow_pickle=True)
        C, C_T_pinv = rz['C'], rz['C_T_pinv']
        ref_region_H, cell_H = rz['ref_region_H'], rz['cell_H']
        print(f'ref_stats exists -> loaded ({ref_path})')
    else:
        print(f'reference window {ref}: forward pass...')
        t, p, s, e = forward_window(model, windows[ref], panel_map, norm_stats, args)
        # eval-row identity vs the stored panel inference. TRUE labels must be
        # bit-identical (same rows, same order = the protocol guarantee); PRED
        # may differ marginally across GPU archs (TF32 / argmax tie-breaks), so
        # it is reported, not asserted -- all detector/repair quantities are
        # computed self-consistently from THIS pass.
        z = np.load(exp / 'inference' / f'window_{ref:02d}.npz', allow_pickle=True)
        id_true = np.array_equal(z['true_labels'].astype(int), t)
        pred_mm = float((z['pred_labels'].astype(int) != p).mean())
        print(f'  identity vs stored npz: true={id_true}, pred mismatch={pred_mm:.5f}')
        assert id_true, 'eval-ROW identity failed on the reference window!'
        C, C_T_pinv, p_ref, ref_region_H, cell_H, cell_M, cell_S = build_ref_stats(t, p, s, K)
        pcnt, wm, ms, _ = region_signals(p, s, K)
        f1_ref = per_class_f1(t, p, K)
        rows, labs, bemb = sample_store(t, e, K, args.bank_per_class,
                                        np.random.RandomState(42))
        atomic_savez(ref_path, C=C, C_T_pinv=C_T_pinv, p_ref=p_ref,
                     ref_region_H=ref_region_H, cell_H=cell_H, cell_M=cell_M,
                     cell_S=cell_S, ref_pcnt=pcnt, ref_margin=wm, ref_msoft=ms,
                     f1_ref=f1_ref, ref_window=ref,
                     bank_rows=rows, bank_lab=labs, bank_emb=bemb,
                     n_total=len(t))
        print(f'  saved {ref_path}')
        del t, p, s, e

    # ---- forward windows ----
    for w in fwd:
        out_path = out_dir / f'window_{w:02d}.npz'
        if out_path.exists():
            print(f'window {w:02d}: exists, skipping')
            continue
        print(f'window {w:02d}: forward pass...', flush=True)
        t, p, s, e = forward_window(model, windows[w], panel_map, norm_stats, args)
        z = np.load(exp / 'inference' / f'window_{w:02d}.npz', allow_pickle=True)
        id_true = np.array_equal(z['true_labels'].astype(int), t)
        pred_mm = float((z['pred_labels'].astype(int) != p).mean())
        id_ok = id_true and pred_mm == 0.0
        if not id_true or pred_mm > 0.01:
            print(f'  identity vs stored npz on window {w:02d}: true={id_true}, '
                  f'pred mismatch={pred_mm:.5f}')
        assert id_true, \
            f'true-label identity failed on window {w:02d} - protocol violation'
        pcnt, wm, ms, _ = region_signals(p, s, K)
        rc, H = r_corr_scores(p, s, K, C, C_T_pinv, ref_region_H, cell_H)
        f1t = per_class_f1(t, p, K)
        nt = np.bincount(t, minlength=K)[:K]
        rows, labs, semb = sample_store(t, e, K, args.store_per_class,
                                        np.random.RandomState(1000 + w))
        atomic_savez(out_path, window=w, pcnt=pcnt, wk_margin=wm, wk_msoft=ms,
                     R_corr=rc, F1_true=f1t, Ntrue=nt,
                     mean_entropy=float(H.mean()), pred_identity=bool(id_ok),
                     samp_rows=rows, samp_lab=labs, samp_emb=semb, n_total=len(t))
        print(f'  saved {out_path} (n={len(t)}, flaggable regions='
              f'{int(np.isfinite(rc).sum())})', flush=True)
        del t, p, s, e
    print('Done.')


if __name__ == '__main__':
    main()
