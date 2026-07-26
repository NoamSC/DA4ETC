"""Frozen / test-time-adaptation inference for Multimodal_WF over TemporalDrift.

Methods:
  vanilla   frozen source model, plain forward.
  tent      entropy-minimization on BatchNorm affine params (episodic per split).
  cotta     mean-teacher EMA + aug-averaged pseudo-labels + stochastic restore.
            episodic per split by default; --continual chains across the day axis.

For each requested split saves results/inference/<run>/<split>.npz with
true_labels, pred_labels, softmax [N,C], embeddings [N,D] — same schema as the
CESNET inference outputs, so the BBSE / "ours" analysis consumes them unchanged.

CoTTA/TENT logic ported from scripts/inference/run_week1_inference_{cotta,tent}.py
(same dict-output model interface + (ppi, flowstats) Gaussian augmentation).
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.multimodal_wf import Multimodal_WF
from train_wf_temporal import WFDataset, NUM_CLASSES

CACHE = _Path("/home/anatbr/dataset/wf_temporal/cache")
FWD_SPLITS = ["valid", "day14", "day30", "day90", "day150", "day270"]


def load_model(ckpt_path, device, seq_len=5000):
    ck = torch.load(ckpt_path, map_location=device)
    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                          ppi_input_channels=2, seq_len=seq_len).to(device)
    model.load_state_dict(ck["model"], strict=True)
    return model


@torch.no_grad()
def infer_vanilla(model, loader, device):
    model.eval()
    T, P, S, E = [], [], [], []
    for (ppi, flow), y in loader:
        out = model((ppi.to(device), flow.to(device)))
        lg = out["class_preds"]
        T.append(y.numpy()); P.append(lg.argmax(1).cpu().numpy())
        S.append(F.softmax(lg, 1).cpu().numpy()); E.append(out["features"].cpu().numpy())
    return map(lambda a: np.concatenate(a), (T, P, S, E))


# ---- TENT ----
def configure_tent(model):
    model.train(); model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.requires_grad_(True); m.track_running_stats = False
            m.running_mean = None; m.running_var = None
    return model


def infer_tent(model, loader, device, lr=1e-3, steps=1):
    configure_tent(model)
    params = [p for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
              for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    T, P, S, E = [], [], [], []
    for (ppi, flow), y in loader:
        ppi, flow = ppi.to(device), flow.to(device)
        for _ in range(steps):
            out = model((ppi, flow))
            lg = out["class_preds"]
            ent = -(lg.softmax(1) * lg.log_softmax(1)).sum(1).mean()
            ent.backward(); opt.step(); opt.zero_grad()
        with torch.no_grad():
            out = model((ppi, flow)); lg = out["class_preds"]
        T.append(y.numpy()); P.append(lg.argmax(1).cpu().numpy())
        S.append(F.softmax(lg, 1).cpu().numpy()); E.append(out["features"].cpu().numpy())
    return map(lambda a: np.concatenate(a), (T, P, S, E))


# ---- CoTTA ----
def configure_cotta(model):
    model.train(); model.requires_grad_(True)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = False; m.running_mean = None; m.running_var = None
    return model


def aug(inputs, std):
    ppi, flow = inputs
    return [ppi + torch.randn_like(ppi) * std, flow + torch.randn_like(flow) * std]


def infer_cotta(model, loader, device, src_state, lr=1e-3, rst_m=0.01, ap=0.9,
                n_aug=32, noise_std=0.02, steps=1):
    anchor = deepcopy(model).to(device); anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    configure_cotta(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    teacher = deepcopy(model).to(device); teacher.eval()
    for p in teacher.parameters():
        p.detach_()
    state = {k: v.to(device) for k, v in src_state.items()
             if all(s not in k for s in ("running_mean", "running_var", "num_batches_tracked"))}
    T, P, S, E = [], [], [], []
    for (ppi, flow), y in loader:
        inp = [ppi.to(device), flow.to(device)]
        for _ in range(steps):
            with torch.no_grad():
                aprob = anchor(inp)["class_preds"].softmax(1).max(1)[0].mean()
                tout = teacher(inp); tlog = tout["class_preds"].detach()
            if aprob < ap:
                tlog = torch.stack([teacher(aug(inp, noise_std))["class_preds"].detach()
                                    for _ in range(n_aug)]).mean(0)
            sout = model(inp); slog = sout["class_preds"]
            loss = -(tlog.softmax(1) * slog.log_softmax(1)).sum(1).mean()
            loss.backward(); opt.step(); opt.zero_grad()
            for p, tp in zip(model.parameters(), teacher.parameters()):
                tp.data.mul_(0.99).add_(p.data, alpha=0.01)
            for nm, m in model.named_modules():
                for pn, p in m.named_parameters(recurse=False):
                    if p.requires_grad:
                        key = f"{nm}.{pn}" if nm else pn
                        if key in state:
                            mask = (torch.rand(p.shape, device=p.device) < rst_m)
                            with torch.no_grad():
                                p.data.copy_(state[key] * mask + p.data * (~mask))
        T.append(y.numpy()); P.append(tlog.argmax(1).cpu().numpy())
        S.append(F.softmax(tlog, 1).cpu().numpy()); E.append(sout["features"].detach().cpu().numpy())
    return map(lambda a: np.concatenate(a), (T, P, S, E))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--method", choices=["vanilla", "tent", "cotta"], default="vanilla")
    ap.add_argument("--splits", nargs="+", default=FWD_SPLITS)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=5000)
    ap.add_argument("--continual", action="store_true", help="cotta: chain across splits")
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = _root / "results" / "inference" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.ckpt, device, args.seq_len)
    src_state = deepcopy(model.state_dict())

    for s in args.splits:
        # TTA (tent/cotta) adapts per batch, so batches must be class-mixed: the
        # cached day splits are sorted by class, so shuffle for TTA (i.i.d. test
        # stream). vanilla runs in eval mode (running BN stats), order-independent.
        tta = args.method in ("tent", "cotta")
        loader = DataLoader(WFDataset(s), batch_size=args.batch_size, shuffle=tta,
                            num_workers=4)
        if args.method == "vanilla":
            model.load_state_dict(src_state, strict=True)
            T, P, S, E = infer_vanilla(model, loader, device)
        elif args.method == "tent":
            # fresh model each split (episodic): configure_* strips BN buffers,
            # so a plain reload would fail — rebuild from checkpoint instead.
            model = load_model(args.ckpt, device, args.seq_len)
            T, P, S, E = infer_tent(model, loader, device, lr=args.lr)
        else:  # cotta
            if not args.continual:
                model = load_model(args.ckpt, device, args.seq_len)
            T, P, S, E = infer_cotta(model, loader, device, src_state, lr=args.lr)
        acc = float((T == P).mean())
        np.savez(out_dir / f"{s}.npz", true_labels=T, pred_labels=P, softmax=S, embeddings=E)
        print(f"[{args.method}] {s}: N={len(T)} acc={acc:.4f} -> {out_dir/f'{s}.npz'}", flush=True)
    print("DONE", args.run_name)


if __name__ == "__main__":
    main()
