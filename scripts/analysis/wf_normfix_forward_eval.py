"""Frozen-forward comparison of the WF day-0 source model under legacy z-score vs
clip+mask (normfix) normalization.

Each model is scored under ITS OWN training-time normalization (legacy model on the
legacy cache, clip+mask model on the clip+mask cache), with identical present-class
macro-F1 code, over the TemporalDrift forward splits. Answers: does the CESNET
normfix (which lifted forward macro-F1 +0.08 on CESNET) help the WF backbone?

CPU/GPU agnostic (use GPU). Writes results/critics/wf_normfix_forward.{json,md}.
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from models.multimodal_wf import Multimodal_WF

NUM_CLASSES = 102
FWD_SPLITS = ["valid", "day14", "day30", "day90", "day150", "day270"]
LEGACY_CACHE = _Path("/home/anatbr/dataset/wf_temporal/cache")
CLIPMASK_CACHE = _Path("/home/anatbr/dataset/wf_temporal/cache_clipmask")
LEGACY_CKPT = _root / "exps/wf_temporal/day0_source/best_model.pth"
CLIPMASK_CKPT = _root / "exps/wf_temporal/day0_source_clipmask/best_model.pth"


class WFDS(Dataset):
    def __init__(self, cache, split):
        z = np.load(cache / f"{split}.npz")
        self.ppi = z["ppi"]; self.flow = z["flowstats"]; self.y = z["y"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return ((torch.from_numpy(self.ppi[i].astype(np.float32)),
                 torch.from_numpy(self.flow[i].astype(np.float32))), int(self.y[i]))


@torch.no_grad()
def eval_split(model, cache, split, device):
    loader = DataLoader(WFDS(cache, split), batch_size=512, shuffle=False, num_workers=4)
    model.eval(); ys, ps = [], []
    for (ppi, flow), y in loader:
        out = model((ppi.to(device), flow.to(device)))
        ps.append(out["class_preds"].argmax(1).cpu().numpy()); ys.append(y.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    acc = float((y == p).mean())
    # present-class macro-F1 (all 102 classes present in every split)
    present = np.unique(y)
    f1s = []
    for c in present:
        tm, pm = y == c, p == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return acc, float(np.mean(f1s)), int(len(present))


def load(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    m = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                      ppi_input_channels=2, seq_len=5000).to(device)
    m.load_state_dict(ck["model"], strict=True)
    return m, float(ck.get("val_macro_f1", float("nan")))


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    legacy_m, legacy_valf1 = load(LEGACY_CKPT, device)
    cm_m, cm_valf1 = load(CLIPMASK_CKPT, device)
    print(f"device={device}")
    print(f"legacy ckpt val_macroF1={legacy_valf1:.4f} | clipmask ckpt val_macroF1={cm_valf1:.4f}")

    rows = {}
    for split in FWD_SPLITS:
        la, lf, ln = eval_split(legacy_m, LEGACY_CACHE, split, device)
        ca, cf, cn = eval_split(cm_m, CLIPMASK_CACHE, split, device)
        rows[split] = {"legacy_acc": la, "legacy_f1": lf,
                       "clipmask_acc": ca, "clipmask_f1": cf,
                       "delta_f1": cf - lf, "n_present": ln}
        print(f"{split:>7}: legacy F1={lf:.4f} acc={la:.4f} | clipmask F1={cf:.4f} "
              f"acc={ca:.4f} | dF1={cf-lf:+.4f}")

    out_json = _root / "results/critics/wf_normfix_forward.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"legacy_val_f1": legacy_valf1, "clipmask_val_f1": cm_valf1,
                   "splits": rows}, f, indent=2)

    lines = [
        "# WF normfix (clip+mask) — frozen-forward comparison",
        "",
        "Does the CESNET clip+mask normfix help the WF (Proteus TemporalDrift) day-0 backbone?",
        "Each model scored under its own training-time normalization; present-class macro-F1.",
        "",
        f"Day-0 val macro-F1: legacy **{legacy_valf1:.4f}** vs clip+mask **{cm_valf1:.4f}** "
        f"({cm_valf1-legacy_valf1:+.4f}).",
        "",
        "| split | legacy F1 | clip+mask F1 | ΔF1 |",
        "|---|---:|---:|---:|",
    ]
    for s in FWD_SPLITS:
        r = rows[s]
        lines.append(f"| {s} | {r['legacy_f1']:.4f} | {r['clipmask_f1']:.4f} | {r['delta_f1']:+.4f} |")
    mean_d = float(np.mean([rows[s]["delta_f1"] for s in FWD_SPLITS if s != "valid"]))
    lines += ["", f"Mean forward ΔF1 (day14..day270): **{mean_d:+.4f}**.", ""]
    verdict = ("HELPS" if mean_d > 0.005 else "HURTS" if mean_d < -0.005 else "NO CHANGE (within noise)")
    lines.append(f"**Verdict:** clip+mask normfix **{verdict}** the WF backbone forward.")
    (_root / "results/critics/wf_normfix_forward.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
