#!/usr/bin/env python
"""
EFFICIENT FINE-TUNE METHODS PANEL on the multimodal CNN backbone.
=================================================================

Does a *smarter* fine-tune beat plain full-net FT and reach MEDIC at the same
label budget?  Built on budget_matched_finetune_bal.py (the CLASS-BALANCED,
leak-free FT base: WeightedRandomSampler ~ 1/bank_count => uniform train prior =>
pi_source = UNIFORM; softmax saved so the downstream CPU scorer
score_budget_ft_priors.py can read the HONEST UNIFORM (raw-argmax) verdict, plus
SOURCE / BBSE / RLLS prior arms, on the vanilla subsample with p2).  The ONLY
thing that changes here vs _bal.py is WHICH PARAMETERS MOVE and HOW; the bank,
seed, sampler, inference protocol, softmax-save and ref16 pass are identical, so
the leak fix is preserved and scoring is byte-identical.

METHODS (--method):
  lpft     Spec A: warm the classifier head (backbone frozen, args.warm_head_ep
           head-only epochs) THEN unfreeze whole net, FT with small LR (--lr, def
           1e-5), early-stop on the bank-val split.  == kumar2022lpft LP-then-FT.
  ewc      Spec B: full-net FT + EWC penalty lambda * sum F_i (th_i - th*_i)^2,
           Fisher F estimated ONCE on the W16 source-cap bank rows; --ewc_lambda.
           lambda=0 == plain FT (control; we already have the 0.689 anchor).
  lora     Spec C: freeze base, inject rank-r LoRA adapters (--lora_rank, def 8)
           on the PPI Conv1d layers + the classifier of Multimodal_CESNET; train
           only the LoRA params + the head bias.  <1% of params move.
  surgical Spec E: freeze all but the LAST conv block (cnn_ppi[12]) + head; also
           log the per-block relative gradient norm at week 41 to confirm the
           last block is auto-selected for our output/label-level shift.

All at B=900 (budget knob), multimodal W16 source, balanced/leak-free, save
softmax + ref16 pass.  OUT: results/critics/ft_methods/<method_tag>/WEEK-2022-<w>.npz
Skip-existing + atomic writes.

RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/finetune_methods.py --method lpft   --weeks 41 --device cuda:0
  python scripts/critics/finetune_methods.py --method ewc  --ewc_lambda 1000 --weeks 41
  python scripts/critics/finetune_methods.py --method lora --lora_rank 8 --weeks 41
  python scripts/critics/finetune_methods.py --method surgical --weeks 41
"""
# --- repo path bootstrap (identical to _bal.py) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import copy
import math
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


# --------------------------------------------------------------------------- #
# LoRA: rank-r low-rank adapter that wraps an existing nn.Conv1d or nn.Linear.
# delta = scaling * B_ @ A_  (A init random-normal, B init zero => delta=0 at
# start, so the wrapped module is byte-identical to the frozen base until trained;
# built-in forgetting resistance).  Base weights are frozen; only A_, B_ move.
# --------------------------------------------------------------------------- #
class LoRAConv1d(nn.Module):
    def __init__(self, base: nn.Conv1d, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        cin = base.in_channels // base.groups
        cout = base.out_channels
        k = base.kernel_size[0]
        # A: (rank, cin, k)  B: (cout, rank, 1) -> compose to (cout, cin, k)
        self.lora_A = nn.Parameter(torch.randn(rank, cin, k) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(cout, rank))

    def forward(self, x):
        out = self.base(x)
        # delta weight (cout, cin, k) = einsum(B (cout,rank), A (rank,cin,k))
        dw = torch.einsum('or,rik->oik', self.lora_B, self.lora_A) * self.scaling
        delta = F.conv1d(x, dw, bias=None, stride=self.base.stride,
                         padding=self.base.padding, groups=self.base.groups)
        return out + delta


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        # keep the head BIAS trainable (cheap, lets the boundary shift like MEDIC)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        out = self.base(x)
        delta = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
        return out + delta


def inject_lora(model, rank):
    """Freeze base, wrap all PPI Conv1d layers + the classifier with LoRA. Returns
    the count of trainable params. Mutates model in place."""
    for p in model.parameters():
        p.requires_grad_(False)
    # PPI Conv1d layers: cnn_ppi is an nn.Sequential; some entries are Conv1d,
    # some are nn.Sequential(Conv1d, ReLU, BN). Wrap every Conv1d found.
    def wrap_convs(seq):
        for i, child in enumerate(seq):
            if isinstance(child, nn.Conv1d):
                seq[i] = LoRAConv1d(child, rank=rank)
            elif isinstance(child, nn.Sequential):
                for j, sub in enumerate(child):
                    if isinstance(sub, nn.Conv1d):
                        child[j] = LoRAConv1d(sub, rank=rank)
    wrap_convs(model.cnn_ppi)
    # classifier (plain Linear head)
    if isinstance(model.classifier, nn.Linear):
        model.classifier = LoRALinear(model.classifier, rank=rank)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n_train


# --------------------------------------------------------------------------- #
# Surgical: freeze all but the last conv block (cnn_ppi[12]) + classifier head.
# --------------------------------------------------------------------------- #
def apply_surgical(model):
    for p in model.parameters():
        p.requires_grad_(False)
    # last conv block = cnn_ppi[12] (the final Conv1d, 300->300, stride 2)
    for p in model.cnn_ppi[12].parameters():
        p.requires_grad_(True)
    for p in model.classifier.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n_train


def block_grad_norms(model):
    """Per-block relative gradient norm (||g_block|| / ||theta_block||) for the
    surgical auto-selection log (lee2023surgical). Requires .grad populated."""
    blocks = {
        'cnn_ppi.0_first': [model.cnn_ppi[0]],
        'cnn_ppi.3-5_mid': [model.cnn_ppi[3], model.cnn_ppi[4], model.cnn_ppi[5]],
        'cnn_ppi.6': [model.cnn_ppi[6]],
        'cnn_ppi.9': [model.cnn_ppi[9]],
        'cnn_ppi.12_last': [model.cnn_ppi[12]],
        'mlp_flowstats': [model.mlp_flowstats],
        'mlp_shared': [model.mlp_shared],
        'classifier': [model.classifier],
    }
    out = {}
    for name, mods in blocks.items():
        gn, wn = 0.0, 0.0
        for m in mods:
            for p in m.parameters():
                wn += float(p.data.norm(2).item()) ** 2
                if p.grad is not None:
                    gn += float(p.grad.data.norm(2).item()) ** 2
        gn, wn = math.sqrt(gn), math.sqrt(wn)
        out[name] = gn / wn if wn > 0 else 0.0
    return out


# --------------------------------------------------------------------------- #
# EWC: Fisher diag on the W16 source-cap bank rows, penalty anchored to source.
# --------------------------------------------------------------------------- #
def estimate_fisher(model, fisher_loader, device, max_batches=200):
    """Diagonal Fisher F_i = E[(d log p(y|x)/d th_i)^2] estimated by the squared
    gradient of the NLL at the model's own prediction (empirical Fisher), averaged
    over the source bank. Uses the TRUE labels of the source-cap rows."""
    model.eval()
    fisher = {n: torch.zeros_like(p, device=device)
              for n, p in model.named_parameters() if p.requires_grad}
    n_seen = 0
    crit = nn.CrossEntropyLoss()
    for bi, ((ppi, fs), lab) in enumerate(fisher_loader):
        if bi >= max_batches:
            break
        ppi, fs, lab = ppi.to(device), fs.to(device), lab.to(device).long()
        model.zero_grad()
        out = model([ppi, fs])['class_preds']
        loss = crit(out, lab)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.data ** 2 * lab.size(0)
        n_seen += lab.size(0)
    for n in fisher:
        fisher[n] /= max(n_seen, 1)
    model.zero_grad()
    return fisher, n_seen


def ewc_penalty(model, fisher, star):
    pen = 0.0
    for n, p in model.named_parameters():
        if n in fisher:
            pen = pen + (fisher[n] * (p - star[n]) ** 2).sum()
    return pen


# --------------------------------------------------------------------------- #
# One forward week, dispatched by method. Mirrors _bal.finetune_week_bal exactly
# (bank, sampler, seed, val split, early-stop-on-val-loss, infer, ref16 pass).
# --------------------------------------------------------------------------- #
def finetune_week_method(week, label_mapping, num_classes, args):
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = B.build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    from budget_matched_finetune import REF_WEEK as _RW
    spec_weeks = np.array([s[0] for s in specs], dtype=np.int64)
    buy_weeks = spec_weeks[spec_weeks > _RW]
    per_buy = {int(u): int((buy_weeks == u).sum()) for u in sorted(np.unique(buy_weeks))}
    exp_B = B.BUDGET
    ok = all(c == exp_B for c in per_buy.values())
    print(f"  [buy-verify] budget B={exp_B}; per-week buys={per_buy}; ALL==B? {ok}",
          flush=True)

    bank_ds = B.BankDataset(ds_cache, specs)
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # ---- class-balanced sampling (identical to _bal.py) ------------------- #
    tr_labels = bank_labels[tr_idx]
    cls_count = np.bincount(tr_labels, minlength=N_CLASSES).astype(np.float64)
    inv = np.zeros(N_CLASSES, dtype=np.float64)
    nz = cls_count > 0
    inv[nz] = 1.0 / cls_count[nz]
    sample_w = inv[tr_labels]
    sample_w = sample_w / sample_w.sum()
    print(f"  [balanced] train rows={len(tr_idx)} present classes={int(nz.sum())}",
          flush=True)
    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(tr_idx), replacement=True, generator=gen)
    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()),
                           batch_size=args.batch_size, sampler=sampler,
                           num_workers=0, drop_last=True)
    val_loader = DataLoader(Subset(bank_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=0)

    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)

    # ---- method-specific parameter selection / wrapping ------------------- #
    fisher = star = None
    if args.method == 'lora':
        n_train = inject_lora(model, args.lora_rank)
        model = model.to(args.device)
        tot = sum(p.numel() for p in model.parameters())
        print(f"  [lora] rank={args.lora_rank} trainable={n_train} / {tot} "
              f"({100.0*n_train/tot:.2f}%)", flush=True)
    elif args.method == 'surgical':
        n_train = apply_surgical(model)
        tot = sum(p.numel() for p in model.parameters())
        print(f"  [surgical] last-block+head trainable={n_train} / {tot} "
              f"({100.0*n_train/tot:.2f}%)", flush=True)
    elif args.method == 'ewc':
        # Fisher on the W16 source-cap rows (spec_week == REF_WEEK).
        src_specs = [s for s in specs if s[0] == _RW]
        src_ds = B.BankDataset(ds_cache, src_specs)
        fisher_loader = DataLoader(src_ds, batch_size=64, shuffle=False, num_workers=0)
        model.train()
        fisher, nf = estimate_fisher(model, fisher_loader, args.device)
        star = {n: p.detach().clone() for n, p in model.named_parameters()
                if p.requires_grad}
        fmean = float(sum(v.sum().item() for v in fisher.values()))
        print(f"  [ewc] Fisher on {nf} source rows; sum(F)={fmean:.4e} "
              f"lambda={args.ewc_lambda}", flush=True)
    # lpft: params handled in the two-phase loop below (all trainable by default)

    model.train()

    def eval_loss():
        model.eval()
        tot, cor, ls = 0, 0, 0.0
        crit = nn.CrossEntropyLoss()
        with torch.no_grad():
            for (ppi, fs), lab in val_loader:
                ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
                out = model([ppi, fs])['class_preds']
                ls += crit(out, lab).item() * lab.size(0)
                cor += (out.argmax(1) == lab).sum().item()
                tot += lab.size(0)
        model.train()
        return ls / max(tot, 1), 100.0 * cor / max(tot, 1)

    crit = nn.CrossEntropyLoss()

    def run_phase(opt, n_epochs, use_ewc=False, log_grad_norms=False):
        nonlocal best_val, best_state, bad
        gn_logged = None
        for ep in range(n_epochs):
            tl, tn = 0.0, 0
            for bi, ((ppi, fs), lab) in enumerate(tr_loader):
                ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
                opt.zero_grad()
                out = model([ppi, fs])['class_preds']
                loss = crit(out, lab)
                if use_ewc and fisher is not None:
                    pen = ewc_penalty(model, fisher, star)
                    loss = loss + args.ewc_lambda * pen
                loss.backward()
                if log_grad_norms and gn_logged is None:
                    gn_logged = block_grad_norms(model)
                opt.step()
                tl += loss.item() * lab.size(0); tn += lab.size(0)
            vl, va = eval_loss()
            print(f"    ep{ep+1}/{n_epochs} train_loss={tl/max(tn,1):.4f} "
                  f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)
            if vl < best_val - 1e-4:
                best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"    early-stop at ep{ep+1} (best val_loss {best_val:.4f})",
                          flush=True)
                    break
        return gn_logged

    best_val, best_state, bad = float('inf'), None, 0
    grad_norm_log = None

    if args.method == 'lpft':
        # PHASE 1: warm the head with the backbone FROZEN (LP arm).
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.classifier.parameters():
            p.requires_grad_(True)
        opt_lp = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=args.head_lr, weight_decay=1e-4)
        print(f"  [lpft] phase1 head-only warm ({args.warm_head_ep} ep) lr={args.head_lr}",
              flush=True)
        run_phase(opt_lp, args.warm_head_ep)
        # reset early-stop state for the FT phase (keep the warmed head as init)
        best_val, best_state, bad = float('inf'), None, 0
        # PHASE 2: unfreeze whole net, FT with SMALL lr from the warmed head.
        for p in model.parameters():
            p.requires_grad_(True)
        opt_ft = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        print(f"  [lpft] phase2 full-net FT ({args.epochs} ep) lr={args.lr}", flush=True)
        run_phase(opt_ft, args.epochs)
    elif args.method == 'ewc':
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        run_phase(opt, args.epochs, use_ewc=True)
    elif args.method == 'surgical':
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=1e-4)
        grad_norm_log = run_phase(opt, args.epochs, log_grad_norms=True)
    elif args.method == 'lora':
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=1e-4)
        run_phase(opt, args.epochs)
    else:
        raise ValueError(args.method)

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- frozen-inference on week w, benchmark protocol (identical to oracle) ----
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, softmax, _ = run_vanilla(model, loader, args.device)

    # ---- ref16 pass on the WEEK-16 source test split (for the CPU BBSE/RLLS) ----
    from budget_matched_finetune import REF_WEEK, VAN_DIR
    rwd = DATASET_ROOT / f'WEEK-2022-{REF_WEEK:02d}'
    rloader = create_week_loader(rwd, label_mapping, batch_size=64, num_workers=0,
                                 data_sample_frac=0.1, seed=42, use_multimodal=True)
    ref_true, _, ref_softmax, _ = run_vanilla(model, rloader, args.device)
    van16 = np.load(VAN_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    ref_sub = van16['embedding_indices']
    if len(ref_true) == len(van16['true_labels']) and np.array_equal(
            ref_true, van16['true_labels']):
        ref_true = ref_true[ref_sub]
        ref_softmax = ref_softmax[ref_sub]
    return true_labels, pred_labels, softmax, ref_true, ref_softmax, grad_norm_log


def method_tag(args):
    if args.method == 'ewc':
        return f'ewc_l{args.ewc_lambda:g}'
    if args.method == 'lora':
        return f'lora_r{args.lora_rank}'
    return args.method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True,
                    choices=['lpft', 'ewc', 'lora', 'surgical'])
    ap.add_argument('--weeks', type=str, default='41,44,47,50,52')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=None,
                    help='FT learning rate. Default 1e-5 for lpft (small, per '
                         'kumar2022lpft), else 1e-4 (== _bal.py plain-FT).')
    ap.add_argument('--head_lr', type=float, default=1e-3,
                    help='lpft phase-1 head-only warm LR.')
    ap.add_argument('--warm_head_ep', type=int, default=2,
                    help='lpft phase-1 head-only warm epochs.')
    ap.add_argument('--ewc_lambda', type=float, default=1000.0)
    ap.add_argument('--lora_rank', type=int, default=8)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--buy_mode', choices=['exact', 'budget'], default='budget')
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--out_dir', default='results/critics/ft_methods')
    args = ap.parse_args()

    if args.lr is None:
        args.lr = 1e-5 if args.method == 'lpft' else 1e-4

    B.args_buy_mode = args.buy_mode
    if args.budget is not None:
        B.BUDGET = int(args.budget)

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    tag = method_tag(args)
    out_dir = ROOT / args.out_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = B.load_label_mapping(DATASET_ROOT)
    print(f"[cfg] method={args.method} tag={tag} weeks={weeks} epochs={args.epochs} "
          f"lr={args.lr} budget={B.BUDGET} classes={num_classes} out={out_dir}",
          flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== {tag} fine-tune -> week {w} =====", flush=True)
        (true_labels, pred_labels, softmax, ref_true, ref_softmax,
         gnl) = finetune_week_method(w, label_mapping, num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        smsum = float(np.mean(softmax.astype(np.float64).sum(1)))
        nan = bool(np.isnan(softmax.astype(np.float64)).any())
        print(f"  [sanity] softmax row-sum mean={smsum:.4f} nan={nan} acc={acc:.4f}",
              flush=True)
        if gnl is not None:
            print(f"  [surgical grad-norms week{w}] " +
                  '  '.join(f'{k}={v:.4f}' for k, v in gnl.items()), flush=True)
        tmp = out.with_name(out.name + '.tmp')
        save = dict(true_labels=true_labels, pred_labels=pred_labels,
                    softmax=softmax.astype(np.float16),
                    ref16_true=ref_true.astype(np.int64),
                    ref16_softmax=ref_softmax.astype(np.float16),
                    model_week=w, source=f'w16_ftmethod_{tag}')
        if gnl is not None:
            save['grad_norm_blocks'] = np.array(
                [f'{k}:{v:.6f}' for k, v in gnl.items()])
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, **save)
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} "
              f"softmax={softmax.shape} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
