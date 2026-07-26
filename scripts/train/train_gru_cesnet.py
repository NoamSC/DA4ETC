"""Train the FS-Net-inspired BiGRU (models/gru_etc.py) on ONE CESNET-TLS week.

Second backbone family for the MEDIC model-agnosticism experiment. Reuses the
existing PPI+flowstats parquet dataloader (no raw packets) and shared input
normalization; trains with the standard trainer (best-on-val checkpoint ->
weights/best_model.pth). Default source week WEEK-2022-16 (canonical healthy
source), seed 42.

Usage:
  python scripts/train/train_gru_cesnet.py --week 16 --train_data_frac 0.25 \
      --num_epochs 25 --batch_size 128 --exp_name cesnet_gru_src16
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
import argparse
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.gru_etc import GRU_ETC
from training.trainer import train_model, train_one_epoch
from training.utils import set_seed, save_config_to_json
from config import Config


class MockSeq(Dataset):
    def __init__(self, n, num_classes):
        self.n, self.k = n, num_classes
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return (torch.randn(3, 30), torch.randn(44)), torch.tensor(i % self.k, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--week', type=int, default=16)
    ap.add_argument('--train_data_frac', type=float, default=0.25)
    ap.add_argument('--val_data_frac', type=float, default=None)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_epochs', type=int, default=25)
    ap.add_argument('--learning_rate', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-5)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--gru_hidden', type=int, default=128)
    ap.add_argument('--gru_layers', type=int, default=2)
    ap.add_argument('--embed_dim', type=int, default=256)
    ap.add_argument('--use_flowstats', action='store_true',
                    help='Fuse the 44-d flowstats via a small MLP (default PPI-only, fs-net style)')
    ap.add_argument('--exp_name', default='cesnet_gru_src16')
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

    exp_path = _root / 'exps' / args.exp_name / f'week_{args.week}'
    if exp_path.exists() and args.override:
        import shutil; shutil.rmtree(exp_path)
    weights_dir = exp_path / 'weights'; plots_dir = exp_path / 'plots'
    weights_dir.mkdir(parents=True, exist_ok=True); plots_dir.mkdir(parents=True, exist_ok=True)

    device = cfg.DEVICE
    def build():
        return GRU_ETC(num_classes=num_classes, ppi_input_channels=3, seq_len=30,
                       gru_hidden=args.gru_hidden, gru_layers=args.gru_layers,
                       embed_dim=args.embed_dim, use_flowstats=args.use_flowstats).to(device)

    # sanity check on synthetic batch
    model = build()
    mock = DataLoader(MockSeq(64, num_classes), batch_size=16, shuffle=True)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-4)
    model.set_epoch(0)
    m = train_one_epoch(model=model, train_loader=mock, criterion=crit, optimizer=opt,
                        device=device, test_loader=None)
    print(f"sanity ok: loss={m['train_loss']:.4f} acc={m['train_acc']:.2f}%")

    model = build()
    # record config for inference-side reconstruction
    cfg_out = {'USE_MULTIMODAL': False, 'BACKBONE': 'gru_etc', 'WEEK': args.week,
               'NUM_CLASSES': num_classes, 'GRU_HIDDEN': args.gru_hidden,
               'GRU_LAYERS': args.gru_layers, 'EMBED_DIM': args.embed_dim,
               'USE_FLOWSTATS': args.use_flowstats, 'SEED': cfg.SEED,
               'TRAIN_DATA_FRAC': frac, 'NORM_STATS': 'normalization_stats.npz'}
    import json
    json.dump(cfg_out, open(exp_path / 'config.json', 'w'), indent=2)

    norm_stats = week_dir.parent / os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
    print(f"norm stats: {norm_stats}")
    train_loader = create_parquet_loader(
        parquet_files=[train_path], label_mapping=label_map, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, data_sample_frac=frac,
        seed=cfg.SEED, normalization_stats=norm_stats)
    test_loader = create_parquet_loader(
        parquet_files=[test_path], label_mapping=label_map, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, data_sample_frac=val_frac,
        seed=cfg.SEED, normalization_stats=norm_stats, drop_last=False)
    print(f"train {len(train_loader.dataset):,}  val {len(test_loader.dataset):,}")

    opt = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    train_model(model=model, train_loader=train_loader, test_loader=test_loader,
                criterion=nn.CrossEntropyLoss(), optimizer=opt, num_epochs=epochs,
                device=device, weights_save_dir=weights_dir, plots_save_dir=plots_dir,
                label_mapping={i: str(i) for i in range(num_classes)}, seed=cfg.SEED)
    print(f"DONE -> {weights_dir / 'best_model.pth'}")


if __name__ == '__main__':
    main()
