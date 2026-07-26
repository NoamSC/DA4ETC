"""Train faithful FS-Net (models/fsnet_etc.py) on ONE CESNET-TLS week.

FS-Net (Liu et al., INFOCOM 2019) is a bi-GRU encoder-decoder over the packet
LENGTH sequence with a reconstruction (autoencoder) auxiliary loss and a compound
encoder+decoder classification feature. Second backbone for the MEDIC
model-agnosticism experiment. Reuses the existing PPI+flowstats parquet dataloader
(no raw packets) and shared input normalization; best-on-val checkpoint with early
stopping -> weights/best_model.pth. Default source week WEEK-2022-16, seed 42.

Because FS-Net's loss = classification CE + reconstruction CE, this script has its
own epoch loop (via model.compute_loss) instead of the shared trainer's CE-only
train_one_epoch.

Usage:
  python scripts/train/train_fsnet_cesnet.py --week 16 --train_data_frac 0.25 \
      --num_epochs 30 --batch_size 128 --exp_name cesnet_fsnet_src16
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
import json
import argparse
import numpy as np
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.fsnet_etc import FSNet_ETC
from training.utils import set_seed
from config import Config


class MockSeq(Dataset):
    def __init__(self, n, num_classes):
        self.n, self.k = n, num_classes
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return (torch.randn(3, 30), torch.randn(44)), torch.tensor(i % self.k, dtype=torch.long)


from itertools import cycle


def run_epoch(model, loader, criterion, optimizer, device, train=True, desc='',
              target_loader=None, lambda_dann=0.0):
    """FS-Net epoch. When target_loader + lambda_dann>0 (DANN training), each source
    batch is paired with an unlabeled target batch; source+target are forwarded
    TOGETHER as one combined batch (so BN sees the mixed distribution, mirroring
    training/trainer.train_one_epoch), the domain CE (source=0/target=1) is added on
    top of FS-Net's class-CE + recon loss, and the GRL reverses feature grads."""
    model.train(train)
    tot_loss = tot_cls = tot_rec = tot_dann = 0.0
    dom_correct = dom_seen = 0
    correct = seen = 0
    tgt_iter = cycle(target_loader) if (train and target_loader is not None and lambda_dann > 0) else None
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for inputs, labels in tqdm(loader, desc=desc, leave=False, ncols=100):
            ppi, fs = inputs[0].to(device), inputs[1].to(device)
            labels = labels.to(device)
            dann_loss = torch.zeros((), device=device)
            if tgt_iter is not None:
                t_inputs, _ = next(tgt_iter)
                t_ppi, t_fs = t_inputs[0].to(device), t_inputs[1].to(device)
                n_src = labels.size(0)
                comb = (torch.cat([ppi, t_ppi], 0), torch.cat([fs, t_fs], 0))
                out = model(comb)
                src_out = {k: (v[:n_src] if v is not None else None) for k, v in out.items()}
                # class + recon losses use ONLY the labeled source half
                loss, cls_loss, rec_loss = model.compute_loss(src_out, labels, criterion)
                dp = out['domain_preds']
                dom_lbl = torch.cat([torch.zeros(n_src, dtype=torch.long, device=device),
                                     torch.ones(dp.size(0) - n_src, dtype=torch.long, device=device)])
                dann_loss = criterion(dp, dom_lbl)
                loss = loss + lambda_dann * dann_loss
                with torch.no_grad():
                    dom_correct += (dp.argmax(1) == dom_lbl).sum().item()
                    dom_seen += dom_lbl.size(0)
                out = src_out
            else:
                out = model((ppi, fs))
                loss, cls_loss, rec_loss = model.compute_loss(out, labels, criterion)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            bs = labels.size(0)
            tot_loss += loss.item() * bs
            tot_cls += cls_loss.item() * bs
            tot_rec += rec_loss.item() * bs
            tot_dann += float(dann_loss.item()) * bs
            correct += (out['class_preds'].argmax(1) == labels).sum().item()
            seen += bs
    d = dict(loss=tot_loss / seen, cls=tot_cls / seen, rec=tot_rec / seen,
             dann=tot_dann / seen, acc=100.0 * correct / seen)
    d['dom_acc'] = 100.0 * dom_correct / dom_seen if dom_seen else 0.0
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--week', type=int, default=16)
    ap.add_argument('--train_data_frac', type=float, default=0.25)
    ap.add_argument('--val_data_frac', type=float, default=None)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=6, help='early-stop patience (epochs)')
    ap.add_argument('--learning_rate', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-5)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--gru_hidden', type=int, default=128)
    ap.add_argument('--gru_layers', type=int, default=2)
    ap.add_argument('--length_vocab', type=int, default=256)
    ap.add_argument('--length_embed_dim', type=int, default=128)
    ap.add_argument('--embed_dim', type=int, default=256)
    ap.add_argument('--recon_alpha', type=float, default=1.0)
    ap.add_argument('--use_iat', action='store_true')
    ap.add_argument('--use_flowstats', action='store_true',
                    help='Fuse the 44-d flowstats (default PPI/length-only, fs-net style)')
    ap.add_argument('--exp_name', default='cesnet_fsnet_src16')
    # DANN (domain-adversarial) training. When --val_week is given with
    # --lambda_dann>0, week `--week` is the labeled SOURCE and --val_week is the
    # unlabeled TARGET; the model is DANN-aligned source->target and val is the
    # target week's test split. Checkpoint dir mirrors the multimodal diagonal
    # sweep: exp_name/week_<target> (one model per target week).
    ap.add_argument('--val_week', type=int, default=None,
                    help='Target week for DANN alignment / validation (default: same as --week)')
    ap.add_argument('--lambda_dann', type=float, default=0.0,
                    help='Weight of the adversarial domain loss (0 = vanilla FS-Net)')
    ap.add_argument('--lambda_rgl', type=float, default=0.1,
                    help='Base GRL reversal weight (only used when lambda_dann>0)')
    ap.add_argument('--lambda_grl_gamma', type=float, default=10.0,
                    help='GRL lambda schedule gamma (only used when lambda_dann>0)')
    ap.add_argument('--override', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='1-epoch tiny GPU smoke: forces frac<=0.02, 1 epoch')
    args = ap.parse_args()

    cfg = Config()
    set_seed(cfg.SEED)  # SEED=42

    dataset_root = _Path(args.dataset_root)
    label_map, num_classes = load_label_mapping(dataset_root)
    print(f"{num_classes} classes")

    week_dir = dataset_root / f'WEEK-2022-{args.week:02d}'
    train_path = week_dir / 'train.parquet'
    test_path = week_dir / 'test.parquet'
    assert train_path.exists() and test_path.exists(), f"missing parquet in {week_dir}"

    frac = min(args.train_data_frac, 0.02) if args.smoke else args.train_data_frac
    epochs = 1 if args.smoke else args.num_epochs
    val_frac = args.val_data_frac if args.val_data_frac is not None else frac

    # DANN: --week is labeled SOURCE, --val_week is unlabeled TARGET (also the val
    # split). Vanilla: val_week defaults to source week. Exp dir keys on the target
    # week so the diagonal sweep writes one model per target week (week_<target>).
    dann = args.lambda_dann > 0 and args.val_week is not None
    target_week = args.val_week if args.val_week is not None else args.week
    val_week_dir = dataset_root / f'WEEK-2022-{target_week:02d}'
    assert val_week_dir.exists(), f"missing target/val week dir {val_week_dir}"

    exp_path = _root / 'exps' / args.exp_name / f'week_{target_week}'
    if exp_path.exists() and args.override:
        import shutil; shutil.rmtree(exp_path)
    weights_dir = exp_path / 'weights'; weights_dir.mkdir(parents=True, exist_ok=True)

    device = cfg.DEVICE

    def build():
        return FSNet_ETC(num_classes=num_classes, ppi_input_channels=3, seq_len=30,
                         length_vocab=args.length_vocab,
                         length_embed_dim=args.length_embed_dim,
                         gru_hidden=args.gru_hidden, gru_layers=args.gru_layers,
                         embed_dim=args.embed_dim, recon_alpha=args.recon_alpha,
                         use_iat=args.use_iat, use_flowstats=args.use_flowstats,
                         lambda_rgl=(args.lambda_rgl if dann else 0.0),
                         lambda_grl_gamma=args.lambda_grl_gamma).to(device)

    # sanity check on synthetic batch
    model = build()
    mock = DataLoader(MockSeq(64, num_classes), batch_size=16, shuffle=True)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-4)
    m = run_epoch(model, mock, crit, opt, device, train=True, desc='sanity')
    print(f"sanity ok: loss={m['loss']:.4f} cls={m['cls']:.4f} rec={m['rec']:.4f} acc={m['acc']:.2f}%")

    model = build()
    cfg_out = {'USE_MULTIMODAL': False, 'BACKBONE': 'fsnet_etc', 'WEEK': args.week,
               'VAL_WEEK': target_week, 'DANN': dann, 'LAMBDA_DANN': args.lambda_dann,
               'LAMBDA_RGL': (args.lambda_rgl if dann else 0.0),
               'LAMBDA_GRL_GAMMA': args.lambda_grl_gamma,
               'NUM_CLASSES': num_classes, 'GRU_HIDDEN': args.gru_hidden,
               'GRU_LAYERS': args.gru_layers, 'EMBED_DIM': args.embed_dim,
               'LENGTH_VOCAB': args.length_vocab, 'LENGTH_EMBED_DIM': args.length_embed_dim,
               'RECON_ALPHA': args.recon_alpha, 'USE_IAT': args.use_iat,
               'USE_FLOWSTATS': args.use_flowstats, 'SEED': cfg.SEED,
               'TRAIN_DATA_FRAC': frac, 'NORM_STATS': 'normalization_stats.npz'}
    json.dump(cfg_out, open(exp_path / 'config.json', 'w'), indent=2)

    norm_stats = week_dir.parent / os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
    print(f"norm stats: {norm_stats}")
    # labeled SOURCE train split (week --week)
    train_loader = create_parquet_loader(
        parquet_files=[train_path], label_mapping=label_map, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, data_sample_frac=frac,
        seed=cfg.SEED, normalization_stats=norm_stats)
    # validation = TARGET week's test split (DANN) or source test split (vanilla)
    test_loader = create_parquet_loader(
        parquet_files=[val_week_dir / 'test.parquet'], label_mapping=label_map,
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        data_sample_frac=val_frac, seed=cfg.SEED, normalization_stats=norm_stats,
        drop_last=False)
    # unlabeled TARGET train split for the adversarial domain loss (DANN only)
    target_loader = None
    if dann:
        target_loader = create_parquet_loader(
            parquet_files=[val_week_dir / 'train.parquet'], label_mapping=label_map,
            batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            data_sample_frac=frac, seed=cfg.SEED, normalization_stats=norm_stats)
        print(f"DANN: source WEEK-2022-{args.week:02d} -> target WEEK-2022-{target_week:02d} "
              f"(lambda_dann={args.lambda_dann}, lambda_rgl={args.lambda_rgl})")
    print(f"train {len(train_loader.dataset):,}  val {len(test_loader.dataset):,}"
          + (f"  target {len(target_loader.dataset):,}" if target_loader else ""))

    opt = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_val = -1.0
    bad = 0
    history = []
    for ep in range(epochs):
        model.set_epoch(ep)
        tr = run_epoch(model, train_loader, criterion, opt, device, train=True, desc=f'train e{ep}',
                       target_loader=target_loader, lambda_dann=args.lambda_dann)
        va = run_epoch(model, test_loader, criterion, opt, device, train=False, desc=f'val e{ep}')
        print(f"[e{ep}] train loss={tr['loss']:.4f} acc={tr['acc']:.2f}%"
              + (f" dann={tr['dann']:.4f} dom_acc={tr['dom_acc']:.1f}%" if dann else "")
              + f" | val loss={va['loss']:.4f} cls={va['cls']:.4f} rec={va['rec']:.4f} acc={va['acc']:.2f}%")
        history.append(dict(epoch=ep, train=tr, val=va))
        if va['acc'] > best_val:
            best_val = va['acc']; bad = 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep,
                        'val_acc': va['acc']}, weights_dir / 'best_model.pth')
            print(f"    * new best val acc {best_val:.2f}% -> saved best_model.pth")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop at epoch {ep} (no val improvement for {args.patience})")
                break
    json.dump(history, open(exp_path / 'history.json', 'w'), indent=2)
    print(f"DONE best_val_acc={best_val:.2f}% -> {weights_dir / 'best_model.pth'}")


if __name__ == '__main__':
    main()
