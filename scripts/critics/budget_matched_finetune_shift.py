#!/usr/bin/env python
"""
BUDGET-MATCHED FULL-NET FINE-TUNE with CURRENT-WEEK LABEL-SHIFT INJECTED.
========================================================================

WHY THIS EXISTS.
  budget_matched_finetune_bal.py trains the full net with a WeightedRandomSampler
  (weight ~ 1/bank_class_count) so the effective training prior is UNIFORM over the
  180 classes -- honest, no current-week label-shift info. That UNIFORM variant gets
  final-quarter macro-F1 ~= 0.6975 (full 41-52), LOSING to MEDIC-narrow 0.718 /
  MEDIC-wide 0.729. MEDIC's edge comes from its current-week label-shift correction.

  THIS SCRIPT asks: does giving the FT model the current-week label shift AT
  TRAINING TIME help, and how much does using the ESTIMATE cost vs the REAL prior?
  We reweight the training sampler so the effective training prior == pi_target:

     sampler weight per labeled bank row of class y = pi_target[y] / bank_count[y]

  --train_prior selects pi_target (computed PER WEEK):
    * uniform        pi_target = uniform over present classes (recovers _bal.py).
    * estimated_bbse pi_target = BBSE estimate of the CURRENT week's label prior,
                     from the FROZEN W16 SOURCE model's confusion matrix (on a
                     labeled W16 ref split) + current-week predicted-label marginal
                     (NO current-week true labels). Deployable.
    * estimated_rlls same, RLLS (regularized, soft confusion) estimate. Deployable.
    * real           pi_target = TRUE current-week label distribution (from current
                     week's true labels). ORACLE upper bound, NOT deployable.

  Everything else (bank, seed, epochs, patience, early-stop, softmax save, inference
  protocol) is IDENTICAL to _bal.py so the ONLY change is the training prior. The
  prior is injected via TRAINING; raw argmax is the prediction (NO post-hoc
  correction). budget=900 (wide operating point, matched to the honest UNIFORM run).

  Does NOT edit _bal.py / _sm.py (other agents own them). Reuses
  budget_matched_finetune's build_bank_rows / BankDataset / model-load verbatim.

OUT: results/critics/budget_ft_shift/<variant>/WEEK-2022-<w>.npz
     (true_labels, pred_labels, softmax float16, pi_target, est meta). buy_mode=budget.

RUN (GPU, slurm killable + --gres=gpu:1), one job per (variant, week):
  python scripts/critics/budget_matched_finetune_shift.py --weeks 41 \
      --train_prior estimated_bbse --buy_mode budget --budget 900 --device cuda:0 \
      --epochs 8 --patience 3 --lr 1e-4 --batch_size 64
"""
# --- repo path bootstrap (identical to the parent) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

import budget_matched_finetune as B          # reuse the exact bank/finetune logic
from temporal_generalization import (load_model_from_checkpoint,
                                      create_week_loader)
from run_inference import run_vanilla

ROOT = B.ROOT
DATASET_ROOT = B.DATASET_ROOT
SRC_CKPT = B.SRC_CKPT
SRC_CFG = B.SRC_CFG
N_CLASSES = B.N_CLASSES
REF_WEEK = B.REF_WEEK
VAN_DIR = B.VAN_DIR


# --------------------------------------------------------------------------- #
# BBSE / RLLS estimation of the current-week prior from the FROZEN W16 SOURCE
# model. Confusion matrix C[k,j]=P(pred=k|true=j) is built on a labeled W16 ref
# split; mu[k]=P(pred=k) on the UNLABELED current week. NO current-week labels.
# Math mirrors labelprior_repair.bbse_target_prior (hard C, lstsq) and
# medic_prior_estimators.estimate_priors['rlls'] (soft C, regularized solve).
# --------------------------------------------------------------------------- #
def _estimate_prior(kind, ref_true, ref_softmax, tgt_softmax):
    """kind in {'bbse','rlls'}. Returns a length-N_CLASSES prior over ALL 180
    classes (classes absent from the ref split get 0). Uses the frozen-source
    softmax on the labeled ref split (ref_true/ref_softmax) and on the unlabeled
    target (tgt_softmax)."""
    classes = np.unique(ref_true).astype(int)
    K = len(classes)
    idx = {int(c): i for i, c in enumerate(classes)}
    # source-val prior over the K present classes
    pv = np.zeros(K)
    for y in ref_true:
        pv[idx[int(y)]] += 1
    pv = pv / max(pv.sum(), 1)

    ref_pred = ref_softmax.argmax(1)
    tgt_pred = tgt_softmax.argmax(1)

    if kind == 'bbse':
        # HARD confusion, column-normalized P(pred=k|true=j), lstsq solve.
        C = np.zeros((K, K))
        for j_true, k_pred in zip(ref_true, ref_pred):
            if int(k_pred) in idx and int(j_true) in idx:
                C[idx[int(k_pred)], idx[int(j_true)]] += 1
        col = C.sum(0, keepdims=True); col[col == 0] = 1.0
        C = C / col
        mu = np.zeros(K)
        for k in tgt_pred:
            if int(k) in idx:
                mu[idx[int(k)]] += 1
        mu = mu / max(mu.sum(), 1)
        eps = 1e-3
        try:
            w = np.linalg.lstsq(C + eps * np.eye(K), mu, rcond=None)[0]
        except np.linalg.LinAlgError:
            w = np.ones(K)
        pit = np.clip(w, 0, None) * pv
    elif kind == 'rlls':
        # SOFT confusion Csoft[k,j]=E_val[p(pred=k|x)|true=j]; regularized solve.
        Csoft = np.zeros((K, K))
        for j in range(K):
            m = ref_true == classes[j]
            if m.sum() > 0:
                Csoft[:, j] = ref_softmax[m][:, classes].mean(0)
        mu = tgt_softmax[:, classes].mean(0)
        lam = 0.01 * np.trace(Csoft.T @ Csoft) / K
        w = np.linalg.solve(Csoft.T @ Csoft + lam * np.eye(K),
                            Csoft.T @ mu + lam * np.ones(K))
        pit = np.clip(w, 0, None) * pv
    else:
        raise ValueError(kind)

    if pit.sum() <= 0:
        pit = pv.copy()
    pit = pit / pit.sum()
    full = np.zeros(N_CLASSES)
    for i, c in enumerate(classes):
        full[int(c)] = pit[i]
    return full


def _frozen_source_pass(label_mapping, num_classes, week, device):
    """Run the FROZEN W16 SOURCE model on (a) the labeled W16 ref subsample and
    (b) the current-week test subsample, under the benchmark protocol. Returns
    (ref_true, ref_softmax, tgt_softmax) on the vanilla-subsample rows."""
    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, device)
    model.eval()
    # ref: week-16 labeled split, restrict to the vanilla subsample indices.
    rwd = DATASET_ROOT / f'WEEK-2022-{REF_WEEK:02d}'
    rloader = create_week_loader(rwd, label_mapping, batch_size=64, num_workers=0,
                                 data_sample_frac=0.1, seed=42, use_multimodal=True)
    ref_true, _, ref_softmax, _ = run_vanilla(model, rloader, device)
    van16 = np.load(VAN_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    ref_sub = van16['embedding_indices']
    if len(ref_true) == len(van16['true_labels']) and np.array_equal(
            ref_true, van16['true_labels']):
        ref_true = ref_true[ref_sub]; ref_softmax = ref_softmax[ref_sub]
    # target: current week test split (unlabeled use) -- full subsample.
    twd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    tloader = create_week_loader(twd, label_mapping, batch_size=64, num_workers=0,
                                 data_sample_frac=0.1, seed=42, use_multimodal=True)
    _, _, tgt_softmax, _ = run_vanilla(model, tloader, device)
    del model
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return ref_true, ref_softmax, tgt_softmax


def compute_pi_target(train_prior, week, label_mapping, num_classes,
                      bank_labels, device):
    """Return (pi_target[N_CLASSES], meta dict). pi_target is the effective TRAINING
    prior we want the sampler to realize. present = classes with >0 bank rows."""
    present = np.unique(bank_labels[bank_labels >= 0]).astype(int)
    meta = {'train_prior': train_prior}

    if train_prior == 'uniform':
        pit = np.zeros(N_CLASSES)
        pit[present] = 1.0 / len(present)
        return pit, meta

    if train_prior == 'real':
        # TRUE current-week label distribution on the frozen benchmark subsample
        # (the exact eval subsample -- oracle, NOT deployable).
        van = np.load(VAN_DIR / f'WEEK-2022-{week:02d}.npz')
        sub_true = van['true_labels'][van['embedding_indices']].astype(np.int64)
        cnt = np.bincount(sub_true, minlength=N_CLASSES).astype(np.float64)
        pit = cnt / cnt.sum()
        meta['n_true'] = int(cnt.sum())
    elif train_prior in ('estimated_bbse', 'estimated_rlls'):
        kind = 'bbse' if train_prior == 'estimated_bbse' else 'rlls'
        ref_true, ref_softmax, tgt_softmax = _frozen_source_pass(
            label_mapping, num_classes, week, device)
        pit = _estimate_prior(kind, ref_true, ref_softmax, tgt_softmax)
        meta['est_kind'] = kind
        meta['n_ref'] = int(len(ref_true))
        meta['n_tgt'] = int(len(tgt_softmax))
    else:
        raise ValueError(train_prior)

    # The sampler can only realize a prior over classes PRESENT in the bank. Zero
    # out (and renormalize over) absent classes; absent classes are unbuyable rows.
    pit = pit.copy()
    absent = np.ones(N_CLASSES, bool); absent[present] = False
    pit[absent] = 0.0
    if pit.sum() <= 0:                     # degenerate -> fall back to uniform
        pit[present] = 1.0 / len(present)
    else:
        pit = pit / pit.sum()
    return pit, meta


def finetune_week_shift(week, label_mapping, num_classes, args):
    """Label-shift-injected variant of _bal.finetune_week_bal. ONLY difference vs
    the balanced (uniform) run: the WeightedRandomSampler weight per row of class y
    is pi_target[y]/bank_count[y] (uniform pi_target recovers 1/bank_count exactly).
    Seed/bank/optimizer/epochs/patience/inference identical."""
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = B.build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    from budget_matched_finetune import REF_WEEK as _RW
    spec_weeks = np.array([s[0] for s in specs], dtype=np.int64)
    buy_weeks = spec_weeks[spec_weeks > _RW]
    per_buy = {int(u): int((buy_weeks == u).sum())
               for u in sorted(np.unique(buy_weeks))}
    exp_B = B.BUDGET
    ok = all(c == exp_B for c in per_buy.values())
    print(f"  [buy-verify] budget B={exp_B}; per-week buys={per_buy}; "
          f"total_buys={int((spec_weeks > _RW).sum())}; ALL==B? {ok}", flush=True)

    # ---- pi_target: the effective TRAINING prior we want to realize ---------- #
    pi_target, est_meta = compute_pi_target(
        args.train_prior, week, label_mapping, num_classes, bank_labels, args.device)
    print(f"  [pi_target] variant={args.train_prior} meta={est_meta}; "
          f"present={int((pi_target > 0).sum())} "
          f"entropy={-np.sum(pi_target[pi_target>0]*np.log(pi_target[pi_target>0])):.3f} "
          f"(uniform max={np.log((pi_target>0).sum()):.3f})", flush=True)

    bank_ds = B.BankDataset(ds_cache, specs)
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # ---- sampling weights: w_i = pi_target[y_i] / bank_count[y_i] ------------- #
    # Effective training prior -> pi_target. uniform pi_target => w_i ~ 1/count_i
    # (recovers _bal.py). count is over the TRAIN rows (val excluded).
    tr_labels = bank_labels[tr_idx]
    cls_count = np.bincount(tr_labels, minlength=N_CLASSES).astype(np.float64)
    inv = np.zeros(N_CLASSES, dtype=np.float64)
    nz = cls_count > 0
    inv[nz] = 1.0 / cls_count[nz]
    sample_w = pi_target[tr_labels] * inv[tr_labels]
    if sample_w.sum() <= 0:                       # guard (should not happen)
        sample_w = inv[tr_labels]
    sample_w = sample_w / sample_w.sum()

    # ---- SANITY: realized (expected) training class freq vs pi_target -------- #
    # E[freq(c)] under the sampler = sum of sample_w over rows of class c.
    realized = np.zeros(N_CLASSES)
    np.add.at(realized, tr_labels, sample_w)
    tv_l1 = float(np.abs(realized - pi_target).sum())
    corr = float(np.corrcoef(realized[nz], pi_target[nz])[0, 1]) if nz.sum() > 1 else 1.0
    top = np.argsort(-pi_target)[:5]
    print(f"  [sampler-check] L1(realized_freq, pi_target)={tv_l1:.4e} "
          f"corr={corr:.4f}; top5 classes pi_target vs realized: "
          f"{[(int(c), round(float(pi_target[c]),4), round(float(realized[c]),4)) for c in top]}",
          flush=True)

    n_present = int(nz.sum())
    print(f"  [{args.train_prior}] train rows={len(tr_idx)} present classes={n_present} "
          f"rarest count={int(cls_count[nz].min())} commonest count="
          f"{int(cls_count[nz].max())}", flush=True)
    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(tr_idx), replacement=True, generator=gen)

    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()),
                           batch_size=args.batch_size, sampler=sampler,
                           num_workers=0, drop_last=False)
    val_loader = DataLoader(Subset(bank_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=0)

    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    def eval_loss():
        model.eval()
        tot, cor, ls = 0, 0, 0.0
        with torch.no_grad():
            for (ppi, fs), lab in val_loader:
                ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
                out = model([ppi, fs])['class_preds']
                ls += crit(out, lab).item() * lab.size(0)
                cor += (out.argmax(1) == lab).sum().item()
                tot += lab.size(0)
        model.train()
        return ls / max(tot, 1), 100.0 * cor / max(tot, 1)

    best_val, best_state, patience, bad = float('inf'), None, args.patience, 0
    for ep in range(args.epochs):
        tl, tn = 0.0, 0
        for (ppi, fs), lab in tr_loader:
            ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
            opt.zero_grad()
            out = model([ppi, fs])['class_preds']
            loss = crit(out, lab)
            loss.backward()
            opt.step()
            tl += loss.item() * lab.size(0); tn += lab.size(0)
        vl, va = eval_loss()
        print(f"    ep{ep+1}/{args.epochs} train_loss={tl/max(tn,1):.4f} "
              f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"    early-stop at ep{ep+1} (best val_loss {best_val:.4f})", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- frozen-inference on week w, benchmark protocol (identical to oracle) ----
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, softmax, _ = run_vanilla(model, loader, args.device)
    return true_labels, pred_labels, softmax, pi_target, est_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', type=str, default='41,44,47,50,52')
    ap.add_argument('--train_prior',
                    choices=['uniform', 'estimated_bbse', 'estimated_rlls', 'real'],
                    required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--buy_mode', choices=['exact', 'budget'], default='budget')
    ap.add_argument('--budget', type=int, default=900,
                    help='per-week flat-random buy count (labels/week). Default 900 '
                         '(wide operating point, matched to the honest UNIFORM run).')
    ap.add_argument('--out_dir', default='results/critics/budget_ft_shift')
    args = ap.parse_args()

    B.args_buy_mode = args.buy_mode
    if args.budget is not None:
        B.BUDGET = int(args.budget)
        print(f"[budget] per-week flat-random buys set to B={B.BUDGET}", flush=True)

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir / args.train_prior
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = B.load_label_mapping(DATASET_ROOT)
    print(f"[cfg] LABEL-SHIFT-INJECTED variant={args.train_prior} weeks={weeks} "
          f"epochs={args.epochs} lr={args.lr} buy_mode={args.buy_mode} "
          f"budget={B.BUDGET} classes={num_classes} out={out_dir}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== {args.train_prior} fine-tune -> week {w} =====", flush=True)
        (true_labels, pred_labels, softmax,
         pi_target, est_meta) = finetune_week_shift(w, label_mapping,
                                                    num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        smsum = float(softmax.astype(np.float64).sum(1).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                pi_target=pi_target.astype(np.float64),
                                train_prior=args.train_prior,
                                model_week=w, source='w16_budget_finetune_shift')
        tmp.replace(out)
        print(f"[week {w}] variant={args.train_prior} n={len(true_labels)} "
              f"acc={acc:.4f} softmax_rowsum_mean={smsum:.4f} "
              f"softmax={softmax.shape} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
