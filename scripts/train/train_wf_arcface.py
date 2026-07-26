"""Train Multimodal_WF on TemporalDrift with an ArcFace (additive angular margin)
head, the WF analog of the CESNET arcface-snapshot backbone (task 69).

Same data handling as train_wf_temporal.py (verbatim WFDataset, no extra norm, so
the embedder is directly comparable to the deployed CE WF backbone). The only
changes: classifier -> ArcMarginProduct (cosine logits), criterion -> ArcFaceLoss,
and EARLY STOPPING with patience so the angular-margin fit does not overfit the
day-0 source (explicit requirement).

After training we dump per-day inference (valid=day0, day14..day270, train) to an
inference dir mirroring results/inference/wf_day0_vanilla/, with
{true_labels, pred_labels, softmax, logits, embeddings} so the OSR sweep can score
CE and ArcFace on the identical protocol.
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
from torch.utils.data import Dataset, DataLoader

from models.multimodal_wf import Multimodal_WF
from models.arcface import ArcMarginProduct, ArcFaceLoss

CACHE = _Path("/home/anatbr/dataset/wf_temporal/cache")
NUM_CLASSES = 102
ALL_SPLITS = ["valid", "day14", "day30", "day90", "day150", "day270", "train"]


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


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for (ppi, flow), y in loader:
        out = model((ppi.to(device), flow.to(device)))
        ps.append(out["class_preds"].argmax(1).cpu().numpy())   # argmax cosine == pred
        ys.append(y.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    acc = float((y == p).mean())
    f1s = []
    for c in range(NUM_CLASSES):
        tm, pm = y == c, p == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return acc, float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="train")
    ap.add_argument("--val", default="valid")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8, help="early-stop patience (epochs w/o val-F1 gain)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=5000)
    ap.add_argument("--arc_s", type=float, default=30.0)
    ap.add_argument("--arc_m", type=float, default=0.5)
    ap.add_argument("--out", default="exps/wf_arcface/best_model.pth")
    ap.add_argument("--inf_dir", default="results/inference/wf_arcface_day0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device} arcface s={args.arc_s} m={args.arc_m} "
          f"epochs<={args.epochs} patience={args.patience}", flush=True)

    train_ds = WFDataset(args.source)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(WFDataset(args.val), batch_size=512, shuffle=False, num_workers=4)

    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                          ppi_input_channels=2, seq_len=args.seq_len,
                          lambda_rgl=0.0).to(device)
    feat_dim = model.classifier.in_features                  # 225
    model.classifier = ArcMarginProduct(feat_dim, NUM_CLASSES).to(device)
    crit = ArcFaceLoss(s=args.arc_s, m=args.arc_m).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1, best_ep, bad = -1.0, -1, 0
    out_p = _Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        model.train()
        tot, cl = 0, 0.0
        for (ppi, flow), y in train_loader:
            ppi, flow, y = ppi.to(device), flow.to(device), y.to(device)
            opt.zero_grad()
            out = model((ppi, flow))
            loss = crit(out["class_preds"], y)               # ArcFaceLoss(cosine, labels)
            loss.backward(); opt.step()
            cl += float(loss); tot += 1
        sched.step()
        acc, f1 = evaluate(model, val_loader, device)
        print(f"[ep {ep:02d}] arcloss={cl/max(tot,1):.3f} val_acc={acc:.4f} "
              f"val_macroF1={f1:.4f} (best={best_f1:.4f}@{best_ep} bad={bad})", flush=True)
        if f1 > best_f1 + 1e-4:
            best_f1, best_ep, bad = f1, ep, 0
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": ep, "val_acc": acc, "val_macro_f1": f1}, args.out)
            print(f"  saved best -> {args.out} (macroF1={f1:.4f})", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"EARLY STOP at ep {ep} (no val gain for {bad} epochs); "
                      f"best macroF1={best_f1:.4f}@{best_ep}", flush=True)
                break
    print(f"DONE best_val_macroF1={best_f1:.4f}@{best_ep}", flush=True)

    # ---- per-day inference dump (matches wf_day0_vanilla format) ----
    ck = torch.load(args.out, map_location=device)
    model.load_state_dict(ck["model"], strict=True); model.eval()
    inf = _Path(args.inf_dir); inf.mkdir(parents=True, exist_ok=True)
    s = args.arc_s
    for split in ALL_SPLITS:
        loader = DataLoader(WFDataset(split), batch_size=512, shuffle=False, num_workers=4)
        T, P, S, L, E = [], [], [], [], []
        with torch.no_grad():
            for (ppi, flow), y in loader:
                out = model((ppi.to(device), flow.to(device)))
                cos = out["class_preds"]                      # [B,C] cosine
                logits = cos * s                              # arcface inference logits
                T.append(y.numpy()); P.append(cos.argmax(1).cpu().numpy())
                S.append(torch.softmax(logits, 1).cpu().numpy())
                L.append(logits.cpu().numpy()); E.append(out["features"].cpu().numpy())
        np.savez(inf / f"{split}.npz",
                 true_labels=np.concatenate(T), pred_labels=np.concatenate(P),
                 softmax=np.concatenate(S), logits=np.concatenate(L),
                 embeddings=np.concatenate(E))
        acc = float((np.concatenate(T) == np.concatenate(P)).mean())
        print(f"  dumped {split}: n={len(np.concatenate(T))} acc={acc:.4f} -> {inf}/{split}.npz", flush=True)
    print("INFERENCE DUMP DONE", flush=True)


if __name__ == "__main__":
    main()
