"""
Train a model on each week of CESNET-TLS-Year22 dataset with 256x256 flowpics.

This script trains a separate model for each week using the pre-split train.parquet
and test.parquet files in each WEEK-2022-XX directory.
"""

# --- repo path bootstrap (added during refactor: keeps flat cross-imports working) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---


import os
import json
import torch
# DataLoader workers shuttle large flowpic tensors through /dev/shm, which is small
# under the slurm cgroup and overflows ("Bus error / out of shared memory"). The
# file_system sharing strategy uses TMPDIR files instead and avoids the crash.
torch.multiprocessing.set_sharing_strategy('file_system')
import argparse
from pathlib import Path
from datetime import datetime
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from data_utils.csv_dataloader import create_csv_flowpic_loader
from data_utils.cesnet_dataloader import create_parquet_loader
from models.configurable_cnn import ConfigurableCNN
from models.multimodal_cesnet import Multimodal_CESNET
from models.transformer_cesnet import make_backbone, BACKBONES
from models.arcface import ArcFaceLoss
from models.rpl import RPLLoss
from training.trainer import train_model, train_one_epoch
from training.utils import set_seed, save_config_to_json
from config import Config

# Canonical definition now lives in the library; re-exported for backward compat
# (scripts still do `from train_per_week_cesnet import load_label_mapping`).
from data_utils.cesnet_labels import load_label_mapping


def get_week_directories(dataset_root):
    """Get all week directories sorted by week number."""
    week_dirs = sorted([d for d in dataset_root.iterdir() if d.is_dir() and d.name.startswith('WEEK-2022-')])
    return week_dirs


class MockDataset(Dataset):
    """Mock dataset for sanity checking the training pipeline."""

    def __init__(self, num_samples, num_classes, use_multimodal, resolution=256):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.use_multimodal = use_multimodal
        self.resolution = resolution

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        label = torch.tensor(idx % self.num_classes, dtype=torch.long)
        if self.use_multimodal:
            ppi = torch.randn(3, 30)
            flowstats = torch.randn(44)
            return (ppi, flowstats), label
        else:
            flowpic = torch.randn(1, self.resolution, self.resolution)
            return flowpic, label


def train_week(cfg, week_dir, label_indices_mapping, num_classes, override=False, val_week_dir=None, enable_profiler=False, use_multimodal=False, run_sanity_check=True, disable_normalization=False):
    """
    Train a model on a single week's data.

    Args:
        cfg: Configuration object
        week_dir: Path to the week directory for training (e.g., WEEK-2022-18)
        label_indices_mapping: Mapping from original label indices to new indices
        num_classes: Number of classes
        override: If True, delete existing experiment and start fresh
        val_week_dir: Path to the week directory for validation (default: same as week_dir)
        enable_profiler: If True, enable PyTorch profiler for the first 2 epochs
        use_multimodal: If True, use Multimodal_CESNET model with PPI and flowstats
        run_sanity_check: If True, run a synthetic batch through the model before loading data

    Returns:
        dict: Training results/metrics
    """
    # Default validation week to training week if not specified
    if val_week_dir is None:
        val_week_dir = week_dir

    week_name = week_dir.name
    val_week_name = val_week_dir.name

    if val_week_dir == week_dir:
        print(f"\n{'='*80}")
        print(f"Training on {week_name}")
        print(f"{'='*80}\n")
    else:
        print(f"\n{'='*80}")
        print(f"Training on {week_name}, Validating on {val_week_name}")
        print(f"{'='*80}\n")

    # Set up paths
    train_path = week_dir / 'train.parquet'
    test_path = val_week_dir / 'test.parquet'

    if not train_path.exists() or not test_path.exists():
        if val_week_dir == week_dir:
            print(f"Warning: Skipping {week_name} - missing train.parquet or test.parquet")
        else:
            print(f"Warning: Skipping - missing train ({train_path.exists()}) or test ({test_path.exists()})")
        return None

    # Create experiment directory using config's experiment name format
    if val_week_dir == week_dir:
        experiment_path = cfg.BASE_EXPERIMENTS_PATH / cfg.EXPERIMENT_NAME.format(week_name)
    else:
        experiment_path = cfg.BASE_EXPERIMENTS_PATH / cfg.EXPERIMENT_NAME.format(f"{week_name}_val_{val_week_name}")

    # Check for existing experiment
    existing_checkpoint = None
    resume_from_epoch = 0

    if experiment_path.exists() and not override:
        print(f"\n{'='*60}")
        print(f"EXISTING EXPERIMENT FOUND: {experiment_path}")
        print(f"{'='*60}")

        weights_save_dir = experiment_path / 'weights'

        # Look for the latest epoch checkpoint
        epoch_files = sorted(weights_save_dir.glob('model_weights_epoch_*.pth'))
        if epoch_files:
            latest_checkpoint = epoch_files[-1]
            print(f"Found checkpoint: {latest_checkpoint.name}")
            # Extract epoch number from filename
            epoch_num = int(latest_checkpoint.stem.split('_')[-1])
            existing_checkpoint = latest_checkpoint
            resume_from_epoch = epoch_num
            print(f"Will resume from epoch {resume_from_epoch + 1}")
        else:
            print("No checkpoint found, starting from scratch")

        print(f"{'='*60}\n")
    elif experiment_path.exists() and override:
        print(f"\n{'='*60}")
        print(f"OVERRIDE MODE: Deleting existing experiment: {experiment_path}")
        print(f"{'='*60}\n")
        import shutil
        shutil.rmtree(experiment_path)

    # Create directories
    experiment_path.mkdir(parents=True, exist_ok=True)
    weights_save_dir = experiment_path / 'weights'
    plots_save_dir = experiment_path / 'plots'
    weights_save_dir.mkdir(parents=True, exist_ok=True)
    plots_save_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    save_config_to_json(config_module=cfg, output_file_path=experiment_path / "config.json")

    # ArcFace config (multimodal only); default off keeps all existing runs identical.
    use_arcface = getattr(cfg, 'ARCFACE', False)
    arcface_s = getattr(cfg, 'ARCFACE_S', 30.0)
    arcface_m = getattr(cfg, 'ARCFACE_M', 0.5)

    # RPL / ARPL config (multimodal only); default off keeps all existing runs identical.
    use_rpl = getattr(cfg, 'RPL', False)
    rpl_lambda = getattr(cfg, 'RPL_LAMBDA', 0.1)
    rpl_gamma = getattr(cfg, 'RPL_GAMMA', 1.0)
    rpl_use_dot = getattr(cfg, 'RPL_USE_DOT', True)
    rpl_adversarial = getattr(cfg, 'RPL_ADVERSARIAL', False)

    # Latent (shared-MLP embedding) dimension. Default 600 keeps every existing
    # run byte-identical; the architecture search overrides it via --mlp_shared_size.
    mlp_shared_size = getattr(cfg, 'MLP_SHARED_SIZE', 600)

    def build_multimodal():
        return make_backbone(
            getattr(cfg, 'BACKBONE', 'mm'),
            num_classes=num_classes,
            flowstats_input_size=44,
            ppi_input_channels=3,
            mlp_shared_size=mlp_shared_size,
            lambda_rgl=cfg.MODEL_PARAMS.get('lambda_rgl', 0.0),
            lambda_grl_gamma=cfg.MODEL_PARAMS.get('lambda_grl_gamma', 10.0),
            arcface=use_arcface,
            rpl=use_rpl, rpl_gamma=rpl_gamma, rpl_use_dot=rpl_use_dot,
        ).to(cfg.DEVICE)

    def build_criterion(m):
        # ArcFace and RPL swap the loss (and the head is constructed to match);
        # default is plain softmax cross-entropy, byte-unchanged for existing runs.
        if use_arcface:
            return ArcFaceLoss(s=arcface_s, m=arcface_m)
        if use_rpl:
            return RPLLoss(m.classifier, lam=rpl_lambda,
                           adversarial=rpl_adversarial).to(cfg.DEVICE)
        return nn.CrossEntropyLoss()

    # Create model first (before loading data) for sanity check
    if use_multimodal:
        model = build_multimodal()
    else:
        cfg.MODEL_PARAMS['num_classes'] = num_classes
        model = ConfigurableCNN(cfg.MODEL_PARAMS).to(cfg.DEVICE)

    # Sanity check: create mock dataloader and run train_one_epoch
    if run_sanity_check:
        print("Running sanity check with mock dataloader...")
        mock_dataset = MockDataset(
            num_samples=32,
            num_classes=num_classes,
            use_multimodal=use_multimodal,
            resolution=cfg.RESOLUTION
        )
        mock_train_loader = DataLoader(mock_dataset, batch_size=8, shuffle=True)
        mock_test_loader = DataLoader(mock_dataset, batch_size=8, shuffle=False)

        mock_optimizer = optim.Adam(model.parameters(), lr=1e-4)
        mock_criterion = build_criterion(model)

        model.set_epoch(0)
        metrics = train_one_epoch(
            model=model,
            train_loader=mock_train_loader,
            criterion=mock_criterion,
            optimizer=mock_optimizer,
            device=cfg.DEVICE,
            lambda_mmd=cfg.LAMBDA_MMD,
            test_loader=mock_test_loader,
            mmd_bandwidths=cfg.MMD_BANDWIDTHS,
            lambda_dann=cfg.LAMBDA_DANN
        )

        print(f"Sanity check passed: train_loss={metrics['train_loss']:.4f}, train_acc={metrics['train_acc']:.2f}%")

        # Reinitialize model after sanity check
        if use_multimodal:
            model = build_multimodal()
        else:
            model = ConfigurableCNN(cfg.MODEL_PARAMS).to(cfg.DEVICE)

    # Create data loaders
    print(f"Loading data from {week_name}...")
    if use_multimodal:
        # Use CESNET parquet loader for multimodal model (PPI + flowstats)
        # disable_normalization=True passes None so inputs are NOT z-scored with the
        # shared stats — used only for the DANN no-normalization CONTRAST experiment
        # (shows the domain classifier separates weeks via raw input-scale differences,
        # a normalization artifact, not real covariate drift). NOT a valid benchmark.
        # CESNET_NORM_STATS env var overrides the shared-stats filename (relative to
        # the dataset root) so the clip+mask normfix stats can be used without touching
        # the default path. Default = 'normalization_stats.npz' (byte-unchanged).
        _stats_name = os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
        normalization_stats_path = None if disable_normalization else week_dir.parent / _stats_name
        if disable_normalization:
            print("  [no_normalization] shared input normalization DISABLED (contrast run)")
        else:
            print(f"  [normalization] using shared stats: {normalization_stats_path}")
        train_loader = create_parquet_loader(
            parquet_files=[train_path],
            label_mapping=label_indices_mapping,
            batch_size=cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            data_sample_frac=cfg.TRAIN_DATA_FRAC,
            seed=cfg.SEED,
            normalization_stats=normalization_stats_path,
        )

        test_loader = create_parquet_loader(
            parquet_files=[test_path],
            label_mapping=label_indices_mapping,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            data_sample_frac=cfg.VAL_DATA_FRAC,
            seed=cfg.SEED,
            normalization_stats=normalization_stats_path,
            drop_last=False,  # Evaluate all test samples
        )
    else:
        # Use flowpic loader for CNN model
        train_loader = create_csv_flowpic_loader(
            [train_path],
            batch_size=cfg.BATCH_SIZE,
            num_workers=cfg.NUM_WORKERS,
            shuffle=True,
            resolution=cfg.RESOLUTION,
            data_sample_frac=cfg.TRAIN_DATA_FRAC,
            seed=cfg.SEED,
            label_mapping=label_indices_mapping,
            log_t_axis=False,
            max_dt_ms=4000,
            dataset_format='cesnet_parquet',
            verbose=True
        )

        test_loader = create_csv_flowpic_loader(
            [test_path],
            batch_size=cfg.BATCH_SIZE,
            num_workers=cfg.NUM_WORKERS,
            shuffle=False,
            resolution=cfg.RESOLUTION,
            data_sample_frac=cfg.VAL_DATA_FRAC,
            seed=cfg.SEED,
            label_mapping=label_indices_mapping,
            log_t_axis=False,
            max_dt_ms=4000,
            dataset_format='cesnet_parquet',
            verbose=True
        )

    print(f"\nDataset sizes:")
    print(f"  Train ({week_name}): {len(train_loader.dataset):,} samples ({len(train_loader)} batches)")
    if val_week_dir == week_dir:
        print(f"  Test: {len(test_loader.dataset):,} samples ({len(test_loader)} batches)")
    else:
        print(f"  Test ({val_week_name}): {len(test_loader.dataset):,} samples ({len(test_loader)} batches)")

    # Create optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    # Build the criterion on the FINAL model instance (RPLLoss holds a reference to
    # model.classifier, so it must bind to the post-sanity-check model).
    criterion = build_criterion(model)
    if use_arcface:
        print(f"Using ArcFace loss (s={arcface_s}, m={arcface_m}) with cosine head")
    elif use_rpl:
        print(f"Using RPL loss (lambda={rpl_lambda}, gamma={rpl_gamma}, "
              f"use_dot={rpl_use_dot}, adversarial={rpl_adversarial}) with "
              f"reciprocal-point head")

    # Create a simple label mapping for visualization (just use indices)
    label_mapping = {i: str(i) for i in range(num_classes)}

    # Train the model
    print(f"\nStarting training for {week_name}...")
    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=cfg.NUM_EPOCHS,
        device=cfg.DEVICE,
        weights_save_dir=weights_save_dir,
        plots_save_dir=plots_save_dir,
        label_mapping=label_mapping,
        lambda_mmd=cfg.LAMBDA_MMD,
        mmd_bandwidths=cfg.MMD_BANDWIDTHS,
        lambda_dann=cfg.LAMBDA_DANN,
        lambda_coral=cfg.LAMBDA_CORAL,
        resume_checkpoint_path=existing_checkpoint,
        resume_from_epoch=resume_from_epoch,
        train_per_epoch_data_frac=cfg.TRAIN_PER_EPOCH_DATA_FRAC,
        seed=cfg.SEED,
        enable_profiler=cfg.ENABLE_PROFILER
    )

    print(f"\n✓ Completed training for {week_name}")
    print(f"  Results saved to: {experiment_path}")

    return {'week': week_name, 'experiment_path': str(experiment_path)}


def main():
    parser = argparse.ArgumentParser(
        description="Train a model on each week of CESNET-TLS-Year22 dataset with 256x256 flowpics"
    )
    parser.add_argument(
        '--dataset_root',
        type=str,
        default='/home/anatbr/dataset/CESNET-TLS-Year22_v2',
        help='Path to CESNET-TLS-Year22 dataset root'
    )
    parser.add_argument(
        '--start_week',
        type=int,
        default=None,
        help='Start from this week number (e.g., 18 for WEEK-2022-18). Default: start from first week'
    )
    parser.add_argument(
        '--end_week',
        type=int,
        default=None,
        help='End at this week number (inclusive). Default: process all weeks'
    )
    parser.add_argument(
        '--week',
        type=int,
        default=None,
        help='Train only on this specific week number (e.g., 18 for WEEK-2022-18)'
    )
    parser.add_argument(
        '--val_week',
        type=int,
        default=None,
        help='Validate on this specific week number (e.g., 40 for WEEK-2022-40). If not specified, uses same week as training'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=None,
        help='Override config NUM_WORKERS for the data loaders. Use 0 to disable '
             'DataLoader multiprocessing (avoids the intermittent /dev/shm "unable to '
             'open shared memory object" crash under the SLURM cgroup).'
    )
    parser.add_argument(
        '--no_normalization',
        action='store_true',
        help='Disable shared input normalization (normalization_stats.npz). Multimodal '
             'only. For the DANN no-normalization CONTRAST experiment, NOT a valid '
             'benchmark run.'
    )
    parser.add_argument(
        '--override',
        action='store_true',
        help='Override existing experiments and start from scratch'
    )
    parser.add_argument(
        '--train_data_frac',
        type=float,
        default=1e-2,
        help='Fraction to load from train.parquet (default: 0.01)'
    )
    parser.add_argument(
        '--val_data_frac',
        type=float,
        default=None,
        help='Fraction to load from test.parquet (default: train_data_frac * train_per_epoch_data_frac)'
    )
    parser.add_argument(
        '--train_per_epoch_data_frac',
        type=float,
        default=1.0,
        help='Fraction of loaded training data to use per epoch (default: 1.0)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help='Batch size for training (default: 64)'
    )
    parser.add_argument(
        '--num_epochs',
        type=int,
        default=15,
        help='Number of training epochs (default: 15)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=3e-3,
        help='Learning rate (default: 3e-3)'
    )
    parser.add_argument(
        '--exp_name',
        type=str,
        default=None,
        help='Experiment name (will be formatted with week name). Default: use value from config.py'
    )
    parser.add_argument(
        '--lambda_rgl',
        type=float,
        default=None,
        help='Lambda RGL for domain adaptation (default: use value from config.py)'
    )
    parser.add_argument(
        '--lambda_dann',
        type=float,
        default=None,
        help='Lambda DANN for domain adaptation (default: use value from config.py)'
    )
    parser.add_argument(
        '--lambda_coral',
        type=float,
        default=None,
        help='Lambda CORAL for domain adaptation (default: use value from config.py)'
    )
    parser.add_argument(
        '--lambda_mmd',
        type=float,
        default=None,
        help='Lambda MMD for domain adaptation (default: use value from config.py)'
    )
    parser.add_argument(
        '--lambda_grl_gamma',
        type=float,
        default=None,
        help='GRL schedule gamma for DANN (default: use value from config.py). '
             'NOTE: with gamma=0 the GRL coefficient is identically 0 (DANN disabled); '
             'use ~10 for a standard DANN schedule.'
    )
    parser.add_argument(
        '--enable_profiler',
        action='store_true',
        help='Enable PyTorch profiler for the first 2 epochs'
    )
    parser.add_argument(
        '--multimodal',
        action='store_true',
        help='Use Multimodal_CESNET model with PPI and flowstats instead of flowpic CNN'
    )
    parser.add_argument(
        '--backbone', choices=BACKBONES, default='mm',
        help='mm = Multimodal_CESNET (main); transformer = Transformer_CESNET (second backbone)')
    parser.add_argument(
        '--mlp_shared_size',
        type=int,
        default=600,
        help='Multimodal only: latent (shared-MLP embedding) dimension. Default 600 '
             '(the published backbone). This is the embedding extracted at inference and '
             'the input width of the classification head. Used by the latent-dim search.'
    )
    parser.add_argument(
        '--skip_sanity_check',
        action='store_true',
        help='Skip the sanity check that runs a synthetic batch through the model before training'
    )
    parser.add_argument(
        '--arcface',
        action='store_true',
        help='Multimodal only: train the classifier with ArcFace (additive angular '
             'margin) loss instead of plain softmax cross-entropy. Replaces the linear '
             'head with a cosine head; the margin is applied in the loss.'
    )
    parser.add_argument(
        '--arcface_s',
        type=float,
        default=30.0,
        help='ArcFace scale s (default: 30.0)'
    )
    parser.add_argument(
        '--arcface_m',
        type=float,
        default=0.5,
        help='ArcFace angular margin m in radians (default: 0.5)'
    )
    parser.add_argument(
        '--rpl',
        action='store_true',
        help='Multimodal only: train the classifier with Reciprocal Point Learning '
             '(RPL/ARPL) instead of plain softmax cross-entropy. Replaces the linear '
             'head with a reciprocal-point head whose logits are negative '
             'reciprocal-point distances; the open-space margin R is applied in the '
             'RPL loss, reserving an open region beyond R for non-members.'
    )
    parser.add_argument(
        '--rpl_lambda',
        type=float,
        default=0.1,
        help='RPL open-space regularization weight (default: 0.1)'
    )
    parser.add_argument(
        '--rpl_gamma',
        type=float,
        default=1.0,
        help='RPL distance scale gamma (default: 1.0)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Override config.SEED (random init, data shuffle). Default: keep '
             'config.SEED (42). Used for multi-seed baseline reruns.'
    )
    parser.add_argument(
        '--rpl_no_dot',
        action='store_true',
        help='RPL: use pure squared-Euclidean distance to the reciprocal points '
             '(drop the dot-product open-space term). Default keeps the dot term.'
    )
    parser.add_argument(
        '--rpl_adversarial',
        action='store_true',
        help='Use the ARPL adversarial variant: also push each sample away from the '
             'other classes reciprocal points (hinge inside R), tightening the '
             'reserved open region (TPAMI 2021).'
    )

    args = parser.parse_args()

    # Create configuration
    cfg = Config()
    # Random seed override (default keeps config.SEED). Used for multi-seed
    # baseline reruns so training-time variance can be reported (Table V).
    if args.seed is not None:
        cfg.SEED = args.seed
    # cfg.RESOLUTION = 256  # Force 256x256 flowpics
    cfg.TRAIN_DATA_FRAC = args.train_data_frac
    cfg.VAL_DATA_FRAC = args.val_data_frac if args.val_data_frac is not None else (args.train_data_frac * args.train_per_epoch_data_frac)
    cfg.TRAIN_PER_EPOCH_DATA_FRAC = args.train_per_epoch_data_frac
    cfg.BATCH_SIZE = args.batch_size
    cfg.NUM_EPOCHS = args.num_epochs
    cfg.LEARNING_RATE = args.learning_rate
    if args.num_workers is not None:
        cfg.NUM_WORKERS = args.num_workers

    # Override experiment name if provided
    if args.exp_name is not None:
        cfg.EXPERIMENT_NAME = args.exp_name

    # Override lambda parameters if provided
    if args.lambda_rgl is not None:
        cfg.MODEL_PARAMS['lambda_rgl'] = args.lambda_rgl

    if args.lambda_dann is not None:
        cfg.LAMBDA_DANN = args.lambda_dann

    if args.lambda_coral is not None:
        cfg.LAMBDA_CORAL = args.lambda_coral

    if args.lambda_mmd is not None:
        cfg.LAMBDA_MMD = args.lambda_mmd

    if args.lambda_grl_gamma is not None:
        cfg.MODEL_PARAMS['lambda_grl_gamma'] = args.lambda_grl_gamma

    # Set profiler flag
    cfg.ENABLE_PROFILER = args.enable_profiler

    # Set multimodal flag
    cfg.USE_MULTIMODAL = args.multimodal

    # Latent (shared-MLP embedding) dimension for the multimodal backbone.
    # Recorded on cfg so it lands in config.json.
    cfg.MLP_SHARED_SIZE = args.mlp_shared_size
    cfg.BACKBONE = args.backbone  # models/transformer_cesnet.py; 'mm' = Multimodal_CESNET

    # ArcFace loss (multimodal only). Recorded on cfg so it lands in config.json.
    cfg.ARCFACE = args.arcface
    cfg.ARCFACE_S = args.arcface_s
    cfg.ARCFACE_M = args.arcface_m
    if args.arcface and not args.multimodal:
        raise ValueError("--arcface is only supported with --multimodal")

    # RPL / ARPL loss (multimodal only). Recorded on cfg so it lands in config.json.
    cfg.RPL = args.rpl
    cfg.RPL_LAMBDA = args.rpl_lambda
    cfg.RPL_GAMMA = args.rpl_gamma
    cfg.RPL_USE_DOT = not args.rpl_no_dot
    cfg.RPL_ADVERSARIAL = args.rpl_adversarial
    if args.rpl and not args.multimodal:
        raise ValueError("--rpl is only supported with --multimodal")
    if args.rpl and args.arcface:
        raise ValueError("--rpl and --arcface are mutually exclusive")

    # Set sanity check flag
    cfg.RUN_SANITY_CHECK = not args.skip_sanity_check

    # Set seed for reproducibility
    set_seed(cfg.SEED)

    # Get dataset root
    dataset_root = Path(args.dataset_root)
    if not dataset_root.exists():
        raise ValueError(f"Dataset root does not exist: {dataset_root}")

    # Load label mapping
    print("Loading label mapping...")
    label_indices_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"Found {num_classes} classes")

    # Get week directories
    week_dirs = get_week_directories(dataset_root)
    print(f"\nFound {len(week_dirs)} week directories")

    # Get validation week directory if specified
    val_week_dir = None
    if args.val_week is not None:
        val_week_dir = dataset_root / f'WEEK-2022-{args.val_week:02d}'
        if not val_week_dir.exists():
            raise ValueError(f"Validation week directory not found: {val_week_dir}")
        print(f"Validation week: WEEK-2022-{args.val_week:02d}")

    # Filter weeks based on arguments
    if args.week is not None:
        # Train on specific week
        week_name = f"WEEK-2022-{args.week:02d}"
        week_dirs = [d for d in week_dirs if d.name == week_name]
        if not week_dirs:
            raise ValueError(f"Week {week_name} not found in dataset")
        print(f"Training on specific week: {week_name}")
    else:
        # Filter by start/end week
        if args.start_week is not None:
            start_name = f"WEEK-2022-{args.start_week:02d}"
            week_dirs = [d for d in week_dirs if d.name >= start_name]

        if args.end_week is not None:
            end_name = f"WEEK-2022-{args.end_week:02d}"
            week_dirs = [d for d in week_dirs if d.name <= end_name]

        print(f"Processing {len(week_dirs)} weeks")

    # Train on each week
    results = []
    for i, week_dir in enumerate(week_dirs, 1):
        print(f"\n{'#'*80}")
        print(f"# Week {i}/{len(week_dirs)}: {week_dir.name}")
        print(f"{'#'*80}")

        result = train_week(
            cfg=cfg,
            week_dir=week_dir,
            label_indices_mapping=label_indices_mapping,
            num_classes=num_classes,
            override=args.override,
            val_week_dir=val_week_dir,
            enable_profiler=args.enable_profiler,
            use_multimodal=cfg.USE_MULTIMODAL,
            run_sanity_check=cfg.RUN_SANITY_CHECK,
            disable_normalization=args.no_normalization
        )

        if result is not None:
            results.append(result)

    # Print summary
    print(f"\n{'='*80}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Successfully trained on {len(results)} weeks")
    print(f"\nResults:")
    for result in results:
        print(f"  {result['week']}: {result['experiment_path']}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
