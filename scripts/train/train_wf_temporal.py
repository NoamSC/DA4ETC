"""Train Multimodal_WF on the TemporalDrift set.

Modes:
  plain   train on a labeled cache split (day-0 source, or a day-N for retrain).
  dann    source = labeled --source split, target = unlabeled --target split;
          class CE on source + domain-adversarial (GRL) on source-vs-target.

Consumes caches from scripts/data_prep/prepare_wf_temporal.py. Saves best-on-valid
(or best-on-held-out) checkpoint. CPU/GPU agnostic (use GPU).
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models.multimodal_wf import Multimodal_WF
from models.dann_utils import compute_grl_lambda

CACHE = _Path("/home/anatbr/dataset/wf_temporal/cache")
NUM_CLASSES = 102


class WFDataset(Dataset):
    def __init__(self, split, idx=None):
        z = np.load(CACHE / f"{split}.npz")
        self.ppi = z["ppi"]; self.flow = z["flowstats"]; self.y = z["y"]
        if idx is not None:
            self.ppi = self.ppi[idx]; self.flow = self.flow[idx]; self.y = self.y[idx]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        ppi = torch.from_numpy(self.ppi[i].astype(np.float32))
        flow = torch.from_numpy(self.flow[i].astype(np.float32))
        return (ppi, flow), int(self.y[i])


def make_split_idx(n, frac, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(n * frac)
    return perm[:k], perm[k:]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for (ppi, flow), y in loader:
        out = model((ppi.to(device), flow.to(device)))
        ps.append(out["class_preds"].argmax(1).cpu().numpy())
        ys.append(y.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    acc = float((y == p).mean())
    # macro-F1
    f1s = []
    for c in range(NUM_CLASSES):
        tm, pm = y == c, p == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return acc, float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "dann"], default="plain")
    ap.add_argument("--source", default="train")
    ap.add_argument("--target", default=None, help="unlabeled target split for dann")
    ap.add_argument("--val", default="valid")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="fraction of --source used for training (rest = held-out eval if <1)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lambda_dann", type=float, default=0.0)
    ap.add_argument("--grl_gamma", type=float, default=10.0)
    ap.add_argument("--seq_len", type=int, default=5000)
    ap.add_argument("--cache", default=None,
                    help="override the input cache dir (e.g. the clip+mask normfix cache). "
                         "Default: /home/anatbr/dataset/wf_temporal/cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump_val_npz", default=None,
                    help="after training, save best-model preds on the val/held-out set here "
                         "(true_labels, pred_labels, softmax, embeddings) for the figure")
    ap.add_argument("--dump_split", default=None,
                    help="if set, dump predictions on this full split instead of the val set "
                         "(used for transductive DANN eval on the target day)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.cache:
        global CACHE
        CACHE = _Path(args.cache)
        print(f"using cache dir: {CACHE}")

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device} mode={args.mode} source={args.source} target={args.target} "
          f"train_frac={args.train_frac} lambda_dann={args.lambda_dann}")

    # train/held-out split of source
    ns = len(np.load(CACHE / f"{args.source}.npz")["y"])
    if args.train_frac < 1.0:
        tr_idx, ho_idx = make_split_idx(ns, args.train_frac, args.seed)
    else:
        tr_idx, ho_idx = None, None
    train_ds = WFDataset(args.source, tr_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=4, pin_memory=True)

    # validation: explicit val split, or held-out portion of source
    if ho_idx is not None:
        val_ds = WFDataset(args.source, ho_idx)
    else:
        val_ds = WFDataset(args.val)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=4)

    tgt_loader = None
    if args.mode == "dann":
        assert args.target and args.lambda_dann > 0
        tgt_ds = WFDataset(args.target)
        tgt_loader = DataLoader(tgt_ds, batch_size=args.batch_size, shuffle=True,
                                drop_last=True, num_workers=4, pin_memory=True)

    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                          ppi_input_channels=2, seq_len=args.seq_len,
                          lambda_rgl=args.lambda_dann, lambda_grl_gamma=args.grl_gamma).to(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1 = -1.0
    Path_out = _Path(args.out); Path_out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        model.train(); model.set_epoch(ep)
        tgt_iter = iter(tgt_loader) if tgt_loader else None
        tot, cls_l, dom_l = 0, 0.0, 0.0
        for (ppi, flow), y in train_loader:
            ppi, flow, y = ppi.to(device), flow.to(device), y.to(device)
            opt.zero_grad()
            out = model((ppi, flow))
            loss = crit(out["class_preds"], y)
            cls_l += float(loss)
            if tgt_iter is not None:
                try:
                    (tppi, tflow), _ = next(tgt_iter)
                except StopIteration:
                    tgt_iter = iter(tgt_loader); (tppi, tflow), _ = next(tgt_iter)
                tout = model((tppi.to(device), tflow.to(device)))
                sd = torch.zeros(len(out["domain_preds"]), dtype=torch.long, device=device)
                td = torch.ones(len(tout["domain_preds"]), dtype=torch.long, device=device)
                dloss = crit(out["domain_preds"], sd) + crit(tout["domain_preds"], td)
                loss = loss + dloss
                dom_l += float(dloss)
            loss.backward(); opt.step(); tot += 1
        sched.step()
        acc, f1 = evaluate(model, val_loader, device)
        print(f"[ep {ep:02d}] cls={cls_l/max(tot,1):.3f} dom={dom_l/max(tot,1):.3f} "
              f"val_acc={acc:.4f} val_macroF1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": ep, "val_acc": acc, "val_macro_f1": f1}, args.out)
            print(f"  saved best -> {args.out} (macroF1={f1:.4f})", flush=True)
    print(f"DONE best_val_macroF1={best_f1:.4f}")

    if args.dump_val_npz:
        ck = torch.load(args.out, map_location=device)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        if args.dump_split:
            dump_loader = DataLoader(WFDataset(args.dump_split), batch_size=512,
                                     shuffle=False, num_workers=4)
        else:
            dump_loader = val_loader
        T, P, S, E = [], [], [], []
        with torch.no_grad():
            for (ppi, flow), y in dump_loader:
                out = model((ppi.to(device), flow.to(device)))
                lg = out["class_preds"]
                T.append(y.numpy()); P.append(lg.argmax(1).cpu().numpy())
                S.append(torch.softmax(lg, 1).cpu().numpy()); E.append(out["features"].cpu().numpy())
        import numpy as _np
        dp = _Path(args.dump_val_npz); dp.parent.mkdir(parents=True, exist_ok=True)
        _np.savez(dp, true_labels=_np.concatenate(T), pred_labels=_np.concatenate(P),
                  softmax=_np.concatenate(S), embeddings=_np.concatenate(E))
        print(f"dumped val preds -> {dp}")


if __name__ == "__main__":
    main()
