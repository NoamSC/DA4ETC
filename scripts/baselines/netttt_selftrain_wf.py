#!/usr/bin/env python
"""
Confidence-thresholded self-training baseline ("silver samples") for the WF
TemporalDrift frozen-source benchmark. WF port of
scripts/baselines/netttt_selftrain.py (chen2025drift recipe): identical
episodic per-time-point protocol, swapping the CESNET multimodal loader /
backbone for the Multimodal_WF backbone + WFDataset day splits.

Protocol (episodic per forward day, matching infer_wf_temporal.py's tent/cotta):
  1. reset model to the day-0 source checkpoint (strict state_dict load),
  2. predict the split's flows in eval mode (frozen source),
  3. keep predictions with max softmax >= --conf_threshold as pseudo-labels,
  4. fully fine-tune the whole model on those pseudo-labels (zero real labels),
  5. re-evaluate on the SAME split's flows in eval mode.

Output: results/inference/wf_selftraining/<split>.npz with
true_labels / pred_labels / softmax / embeddings (same schema as
infer_wf_temporal.py), so fig_wf_maintenance consumes it unchanged.

Usage:
    python scripts/baselines/netttt_selftrain_wf.py --splits day14   # smoke
    python scripts/baselines/netttt_selftrain_wf.py                  # full
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.multimodal_wf import Multimodal_WF
from train_wf_temporal import WFDataset, NUM_CLASSES

FWD_SPLITS = ["valid", "day14", "day30", "day90", "day150", "day270"]
# per-split seed offsets keep fine-tune shuffling deterministic yet distinct
SPLIT_SEED = {s: i for i, s in enumerate(FWD_SPLITS)}


@torch.no_grad()
def collect_split(model, loader, device):
    """Single eval-mode pass: cache inputs (CPU) + source-model logits, in loader
    order (shuffle=False), so saved arrays are row-aligned with the vanilla run."""
    model.eval()
    ppis, flows, labels_l, logits_l = [], [], [], []
    for (ppi, flow), y in loader:
        out = model((ppi.to(device), flow.to(device)))
        ppis.append(ppi.cpu()); flows.append(flow.cpu())
        labels_l.append(y); logits_l.append(out["class_preds"].cpu())
    return (torch.cat(ppis), torch.cat(flows),
            torch.cat(labels_l).long(), torch.cat(logits_l))


def finetune(model, ppi, flow, pseudo, device, lr, epochs, batch_size, seed):
    """FFT (whole model) on the pseudo-labeled subset, cross-entropy loss."""
    model.train(); model.requires_grad_(True)
    ds = TensorDataset(ppi, flow, pseudo)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb_ppi, xb_flow, yb in loader:
            if xb_ppi.shape[0] == 1:
                continue  # BatchNorm in train mode needs >1 sample
            out = model((xb_ppi.to(device), xb_flow.to(device)))
            loss = F.cross_entropy(out["class_preds"], yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * xb_ppi.shape[0]; n += xb_ppi.shape[0]
        print(f"    ft epoch {ep + 1}/{epochs}: mean CE {tot / max(n, 1):.4f}")


@torch.no_grad()
def evaluate_cached(model, ppi, flow, device, batch_size):
    model.eval()
    logits_l, emb_l = [], []
    for i in range(0, len(ppi), batch_size):
        out = model((ppi[i:i + batch_size].to(device), flow[i:i + batch_size].to(device)))
        logits_l.append(out["class_preds"].cpu()); emb_l.append(out["features"].cpu())
    return torch.cat(logits_l), torch.cat(emb_l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exps/wf_temporal/day0_source/best_model.pth")
    ap.add_argument("--output_dir", default="results/inference/wf_selftraining")
    ap.add_argument("--splits", nargs="+", default=FWD_SPLITS)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=5000)
    ap.add_argument("--device", default="cuda:0")
    # self-training hyperparameters (chen2025drift, same defaults as CESNET port)
    ap.add_argument("--conf_threshold", type=float, default=0.997)
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--ft_epochs", type=int, default=3)
    ap.add_argument("--ft_batch_size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = _root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(_root / args.ckpt, map_location=device)
    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                          ppi_input_channels=2, seq_len=args.seq_len).to(device)
    model.load_state_dict(ck["model"], strict=True)
    source_state = deepcopy(model.state_dict())
    print(f"Loaded source model from {args.ckpt} | self-training "
          f"(threshold={args.conf_threshold}, FFT lr={args.ft_lr}, "
          f"epochs={args.ft_epochs}, ft_bs={args.ft_batch_size})")

    for s in args.splits:
        out_path = out_dir / f"{s}.npz"
        if out_path.exists():
            print(f"  {s}: exists, skipping"); continue
        t0 = time.time()
        model.load_state_dict(source_state)  # episodic reset (params + BN buffers)
        loader = DataLoader(WFDataset(s), batch_size=args.batch_size, shuffle=False,
                            num_workers=4)
        ppi, flow, true, logits0 = collect_split(model, loader, device)
        softmax0 = F.softmax(logits0, 1)
        conf, vanilla_pred = softmax0.max(1)
        vanilla_acc = (vanilla_pred == true).float().mean().item()

        mask = conf >= args.conf_threshold
        n_pseudo = int(mask.sum())
        pseudo = vanilla_pred[mask]
        pl_prec = ((pseudo == true[mask]).float().mean().item()
                   if n_pseudo else float("nan"))
        print(f"  {s}: vanilla acc {vanilla_acc:.4f} | pseudo-labels "
              f"{n_pseudo}/{len(true)} ({n_pseudo / len(true):.1%}), "
              f"precision {pl_prec:.4f}")

        if n_pseudo >= 2:
            seed = args.seed + SPLIT_SEED.get(s, 0)
            torch.manual_seed(seed)
            finetune(model, ppi[mask], flow[mask], pseudo, device,
                     lr=args.ft_lr, epochs=args.ft_epochs,
                     batch_size=args.ft_batch_size, seed=seed)
        else:
            print("    <2 pseudo-labels — skipping fine-tune (predictions = vanilla)")

        logits1, emb1 = evaluate_cached(model, ppi, flow, device, args.batch_size)
        softmax1 = F.softmax(logits1, 1)
        pred = softmax1.argmax(1)
        adapted_acc = (pred == true).float().mean().item()
        print(f"    adapted acc {adapted_acc:.4f} (delta {adapted_acc - vanilla_acc:+.4f}) "
              f"[{time.time() - t0:.0f}s]")

        # write through a file handle so np.savez does not auto-append ".npz"
        tmp = out_path.with_name(out_path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, true_labels=true.numpy(), pred_labels=pred.numpy(),
                     softmax=softmax1.numpy(), embeddings=emb1.numpy(),
                     vanilla_pred_labels=vanilla_pred.numpy(), pseudo_mask=mask.numpy())
        tmp.replace(out_path)
        print(f"    saved {len(true)} samples -> {out_path}")
    print("DONE wf_selftraining")


if __name__ == "__main__":
    main()
