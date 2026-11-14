#!/usr/bin/env python
"""
UniAlign train-better-once baseline for the frozen-source weekly benchmark.

Method provenance
-----------------
Wang et al., "UniAlign: A Model-Agnostic Framework for Robust Network Traffic
Classification under Distribution Shifts" (wang2026unialign, arXiv:2605.17575).
UniAlign is a domain-generalization ROBUST-TRAINING framework: it needs S > 1
labeled source domains at training time ("We further assume S > 1 for all
considered settings"), zero target/test-time data, and a label space shared
across domains. It adds two modules on top of standard supervised training:

  1. Domain alignment fine-tuning (Sec. III-B):
       L = L_CE-LS + alpha * (L_mean + L_cov)                      (Eq. 7)
       L_mean = S(S-1)/2 * (1/D)   * sum_{i<j} ||mu_i - mu_j||_F^2 (Eq. 1)
       L_cov  = S(S-1)/2 * (1/D^2) * sum_{i<j} ||C_i  - C_j ||_F^2 (Eq. 2)
     computed on the encoder representation (here: Multimodal_CESNET
     `features`, the mlp_shared output, D=600), with label smoothing
     eps=0.1 and alpha=0.5 (their Sec. IV-A hyperparameters); each
     optimization step draws a batch of 64 per domain ("the batch size
     per domain is set to 64").

  2. Stable model ensembling (Sec. III-C, Algorithm 1): online flat-valley
     detection on the validation-loss trajectory (convergence patience
     N_s=10, overfit patience N_e=5, tolerance ratio r=1.1) followed by
     temperature-weighted checkpoint averaging (tau=0.01, Eq. 9-10).

Faithful instantiation with ONE labeled source week
---------------------------------------------------
UniAlign's own CICIDS2017 setup treats each collection DAY as an individual
domain. CESNET-TLS-Year22 WEEK-2022-16 is collected over 7 days
(2022-04-18 .. 2022-04-24, day boundary at 21:00 UTC), so the week's 7 days
are used as the S=7 source domains, derived from TIME_FIRST *inside
train.parquet* (the per-day directories mix train+test rows, so using them
directly would leak test flows). Weekday/weekend volume and mix differences
make these genuinely non-identical collection conditions. Deployment weeks
17..52 remain strictly out-of-distribution and are never touched.

Comparability: same backbone (Multimodal_CESNET), optimizer (Adam lr 3e-3,
wd 1e-4), shared normalization stats, seed 42, 100 epochs and ~10% of the
week's train rows per epoch (826k samples) as the untouched week-16 source
model (exps/cesnet_multimodal_each_week_train_v01/week_16). Validation =
week-16 test.parquet at frac 0.1 (in-week, deployment-legal; UniAlign's
protocol also validates on held-out source-domain data). Only the training
objective + checkpoint selection differ, which is exactly UniAlign's claim
("seamlessly integrated into existing supervised NTC models").

Output: exps/<exp_name>/weights/best_model.pth in the trainer's checkpoint
format + config.json, so scripts/inference/run_inference.py --method vanilla
consumes it unchanged. A rolling unialign_state.pth enables --requeue resume
and is deleted on success (no per-epoch checkpoints are kept).

Usage:
    python scripts/baselines/unialign_train.py --mock       # smoke test
    python scripts/baselines/unialign_train.py              # real run
"""

# --- repo path bootstrap (same as other scripts) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import json
import math
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

torch.multiprocessing.set_sharing_strategy('file_system')

from data_utils.cesnet_dataloader import ParquetCESNETDataset, create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.multimodal_cesnet import Multimodal_CESNET
from models.transformer_cesnet import make_backbone, BACKBONES
from training.utils import set_seed


# ── data ──────────────────────────────────────────────────────────────────────

# Same default column list as ParquetCESNETDataset, plus TIME_FIRST for the
# day-domain assignment.
_BASE_COLUMNS = [
    "APP",
    "PPI_IPT", "PPI_DIRECTIONS", "PPI_SIZES",
    "BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV",
    "DURATION", "PPI_LEN", "PPI_DURATION", "PPI_ROUNDTRIPS",
    "PHIST_SRC_SIZES", "PHIST_DST_SIZES",
    "PHIST_SRC_IPT", "PHIST_DST_IPT", "FLOW_ENDREASON_IDLE",
    "FLOW_ENDREASON_ACTIVE", "FLOW_ENDREASON_END",
    "FLOW_ENDREASON_OTHER",
]


class DayDomainParquetDataset(ParquetCESNETDataset):
    """Week train.parquet with a per-row collection-day domain id (0..6).

    The dataset's collection day runs 21:00 UTC to 21:00 UTC (the per-day
    flows-*.parquet files span exactly that window), so shifting TIME_FIRST
    by +3h and taking the date reproduces the dataset's own day organization.
    TIME_FIRST is hour-rounded; the flows stamped exactly on the final 21:00
    boundary (which would spill into an 8th day) are clipped into the last day.
    """

    def __init__(self, parquet_file, label_mapping, normalization_stats,
                 boundary_shift_hours=3):
        super().__init__(
            parquet_files=[parquet_file],
            label_mapping=label_mapping,
            data_sample_frac=None,
            columns=_BASE_COLUMNS + ["TIME_FIRST"],
            normalization_stats=normalization_stats,
        )
        assert len(self.dfs) == 1
        df = self.dfs[0]
        ts = pd.to_datetime(df["TIME_FIRST"])
        day = (ts + pd.Timedelta(hours=boundary_shift_hours)).dt.date
        uniq = sorted(pd.unique(day))
        if len(uniq) == 8:
            # trailing 21:00 boundary spill -> clip into the 7th day
            day = day.where(day != uniq[-1], uniq[-2])
            uniq = uniq[:-1]
        assert len(uniq) == 7, f"expected 7 day domains, got {uniq}"
        day_to_id = {d: i for i, d in enumerate(uniq)}
        self.domain_days = [str(d) for d in uniq]
        self.domain_ids = day.map(day_to_id).to_numpy(dtype=np.int64)
        df.drop(columns=["TIME_FIRST"], inplace=True)
        self.domain_indices = [
            np.flatnonzero(self.domain_ids == i) for i in range(7)
        ]


class MockDayDomainDataset(Dataset):
    """Synthetic 7-domain dataset for the --mock smoke test."""

    def __init__(self, n_per_domain=512, num_classes=10, num_domains=7, seed=0):
        g = torch.Generator().manual_seed(seed)
        n = n_per_domain * num_domains
        self.ppi = torch.randn(n, 3, 30, generator=g)
        self.flowstats = torch.randn(n, 44, generator=g)
        self.labels = torch.randint(0, num_classes, (n,), generator=g)
        self.domain_ids = np.repeat(np.arange(num_domains), n_per_domain)
        # shift each domain's features so alignment has something to align
        for d in range(num_domains):
            m = self.domain_ids == d
            self.flowstats[torch.tensor(m)] += 0.5 * d
        self.domain_indices = [np.flatnonzero(self.domain_ids == d)
                               for d in range(num_domains)]
        self.domain_days = [f"mock-day-{d}" for d in range(num_domains)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.ppi[idx], self.flowstats[idx]), self.labels[idx]


def build_epoch_batches(domain_indices, steps, batch_per_domain, rng):
    """List of `steps` index-batches; each batch = batch_per_domain indices
    from EVERY domain, concatenated domain-major (chunk d = domain d)."""
    per_domain = []
    for idx in domain_indices:
        need = steps * batch_per_domain
        assert len(idx) >= need, f"domain too small: {len(idx)} < {need}"
        pick = rng.choice(len(idx), size=need, replace=False)
        per_domain.append(idx[pick].reshape(steps, batch_per_domain))
    return [
        np.concatenate([per_domain[d][s] for d in range(len(domain_indices))]).tolist()
        for s in range(steps)
    ]


# ── UniAlign losses (Eqs. 1-3) ────────────────────────────────────────────────

def alignment_loss(features, num_domains, batch_per_domain):
    """L_mean + L_cov over domain-major feature chunks. Literal Eq. 1-2
    prefactor S(S-1)/2 as typeset in the paper."""
    S, B = num_domains, batch_per_domain
    D = features.shape[1]
    z = features.view(S, B, D)
    mu = z.mean(dim=1)                               # (S, D)
    zc = z - mu.unsqueeze(1)
    cov = torch.matmul(zc.transpose(1, 2), zc) / (B - 1)   # (S, D, D)

    pref = S * (S - 1) / 2.0
    mu_d2 = torch.cdist(mu, mu, p=2).pow(2)
    l_mean = pref / D * torch.triu(mu_d2, diagonal=1).sum()
    cov_flat = cov.reshape(S, -1)
    cov_d2 = torch.cdist(cov_flat, cov_flat, p=2).pow(2)
    l_cov = pref / (D * D) * torch.triu(cov_d2, diagonal=1).sum()
    return l_mean, l_cov


# ── stable model ensembling (Algorithm 1) ─────────────────────────────────────

def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class StableEnsembler:
    """Online flat-valley detection + temperature-weighted averaging.

    Follows Algorithm 1: converge queue Q_c (cap N_s), overfit queue Q_o
    (cap N_e). UPDATE weights w~ = exp((e_ts/e)/tau) are handled in log
    space (tau=0.01 makes them astronomically large otherwise)."""

    def __init__(self, n_s=10, n_e=5, r=1.1, tau=0.01):
        self.n_s, self.n_e, self.r, self.tau = n_s, n_e, r, tau
        self.qc = deque()          # (epoch, state, loss)
        self.qo = deque(maxlen=n_e)  # loss only
        self.t_s = None
        self.e_ts = None
        self.gamma = None
        self.theta = None          # ensembled params (cpu)
        self.log_wcum = None
        self.merged_epochs = []

    def _update(self, state, e):
        log_w = (self.e_ts / e) / self.tau
        if self.theta is None:
            self.theta = {k: v.clone() for k, v in state.items()}
            self.log_wcum = log_w
        else:
            beta = math.exp(log_w - np.logaddexp(self.log_wcum, log_w))
            for k, v in state.items():
                if torch.is_floating_point(v):
                    self.theta[k].mul_(1.0 - beta).add_(v, alpha=beta)
                else:
                    self.theta[k] = v.clone()
            self.log_wcum = float(np.logaddexp(self.log_wcum, log_w))

    def step(self, epoch, state, val_loss):
        """Feed one epoch (Algorithm 1 lines 8-19). Returns True when the
        overfit point t_e is reached (training should stop)."""
        # line 8: enqueue; before the valley is found, a full Q_c evicts its
        # head unmerged (pre-valley epochs are discarded)
        self.qc.append((epoch, state, val_loss))
        if len(self.qc) > self.n_s:
            self.qc.popleft()
        self.qo.append(val_loss)

        # lines 9-10: overfit detection (checkpoints still queued are NOT merged)
        if self.gamma is not None and len(self.qo) == self.n_e \
                and all(e > self.gamma for e in self.qo):
            return True

        # lines 11-16: convergence detection (head loss is the queue minimum)
        if self.t_s is None and len(self.qc) == self.n_s \
                and self.qc[0][2] <= min(e for _, _, e in self.qc):
            self.t_s = self.qc[0][0]
            self.e_ts = self.qc[0][2]
            self.gamma = self.r * float(np.mean([e for _, _, e in self.qc]))
            for _ in range(self.n_s - self.n_e):
                ep, st, e = self.qc.popleft()
                self._update(st, e)
                self.merged_epochs.append(ep)
        # lines 17-19: converged but not yet overfitted -> merge the head
        elif self.t_s is not None:
            ep, st, e = self.qc.popleft()
            self._update(st, e)
            self.merged_epochs.append(ep)
        return False

    # -- resume support ------------------------------------------------------
    def state_dict(self):
        return {
            'qc': [(ep, st, e) for ep, st, e in self.qc],
            'qo': list(self.qo),
            't_s': self.t_s, 'e_ts': self.e_ts, 'gamma': self.gamma,
            'theta': self.theta, 'log_wcum': self.log_wcum,
            'merged_epochs': self.merged_epochs,
            'n_s': self.n_s, 'n_e': self.n_e, 'r': self.r, 'tau': self.tau,
        }

    def load_state_dict(self, sd):
        self.qc = deque(sd['qc'])
        self.qo = deque(sd['qo'], maxlen=self.n_e)
        self.t_s, self.e_ts, self.gamma = sd['t_s'], sd['e_ts'], sd['gamma']
        self.theta, self.log_wcum = sd['theta'], sd['log_wcum']
        self.merged_epochs = sd['merged_epochs']


# ── evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device):
    """Plain CE validation loss (Eq. 4) + accuracy, eval mode."""
    model.eval()
    tot_loss, tot_correct, tot_n = 0.0, 0, 0
    for inputs, labels in loader:
        labels = labels.to(device).long()
        inputs = [x.to(device) for x in inputs]
        logits = model(inputs)['class_preds']
        tot_loss += F.cross_entropy(logits, labels, reduction='sum').item()
        tot_correct += (logits.argmax(1) == labels).sum().item()
        tot_n += labels.numel()
    return tot_loss / tot_n, 100.0 * tot_correct / tot_n


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    p.add_argument('--week', type=int, default=16)
    p.add_argument('--exp_name', default='baseline_unialign_w16/week_16')
    p.add_argument('--num_epochs', type=int, default=100)
    p.add_argument('--batch_per_domain', type=int, default=64)   # paper Sec. IV-A
    p.add_argument('--per_epoch_frac', type=float, default=0.1)  # baseline parity
    p.add_argument('--val_frac', type=float, default=0.1)        # baseline parity
    p.add_argument('--lr', type=float, default=3e-3)             # baseline parity
    p.add_argument('--weight_decay', type=float, default=1e-4)   # baseline parity
    p.add_argument('--alpha', type=float, default=0.5)           # paper
    p.add_argument('--backbone', choices=BACKBONES, default='mm')
    p.add_argument('--init_ckpt', default='', help='start from this checkpoint (default: from scratch, as the TLS main run)')
    p.add_argument('--label_smoothing', type=float, default=0.1)  # paper
    p.add_argument('--n_s', type=int, default=10)                # paper
    p.add_argument('--n_e', type=int, default=5)                 # paper
    p.add_argument('--r', type=float, default=1.1)               # paper
    p.add_argument('--tau', type=float, default=0.01)            # paper
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--val_batch_size', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--mock', action='store_true',
                   help='synthetic smoke test on CPU (no dataset load)')
    args = p.parse_args()

    if args.mock:
        args.device = 'cpu'
        args.num_epochs = 25
        args.n_s, args.n_e = 4, 2
        args.num_workers = 0
        args.exp_name = 'baseline_unialign_w16_mock/week_16'

    set_seed(args.seed)
    device = args.device
    S = 7

    exp_path = Path('exps') / args.exp_name
    weights_dir = exp_path / 'weights'
    weights_dir.mkdir(parents=True, exist_ok=True)
    state_path = weights_dir / 'unialign_state.pth'

    # ---------------- data ----------------
    if args.mock:
        num_classes = 10
        train_ds = MockDayDomainDataset(n_per_domain=512, num_classes=num_classes)
        val_ds = MockDayDomainDataset(n_per_domain=64, num_classes=num_classes, seed=1)
        val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
        steps_per_epoch = 6
    else:
        dataset_root = Path(args.dataset_root)
        week_dir = dataset_root / f'WEEK-2022-{args.week:02d}'
        label_mapping, num_classes = load_label_mapping(dataset_root)
        import os as _os
        norm_stats = dataset_root / _os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
        print(f"Loading {week_dir / 'train.parquet'} (full week, 7 day domains)...")
        t0 = time.time()
        train_ds = DayDomainParquetDataset(
            week_dir / 'train.parquet', label_mapping, norm_stats)
        print(f"  loaded {len(train_ds):,} rows in {time.time()-t0:.0f}s")
        for d, (day, idx) in enumerate(zip(train_ds.domain_days,
                                           train_ds.domain_indices)):
            print(f"  domain {d}: {day}  {len(idx):,} flows")
        val_loader = create_parquet_loader(
            parquet_files=[week_dir / 'test.parquet'],
            label_mapping=label_mapping,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            data_sample_frac=args.val_frac,
            seed=args.seed,
            normalization_stats=norm_stats,
            drop_last=False,
        )
        print(f"  val: {len(val_loader.dataset):,} rows "
              f"(week-{args.week} test.parquet frac {args.val_frac})")
        steps_per_epoch = int(args.per_epoch_frac * len(train_ds)
                              / (S * args.batch_per_domain))

    print(f"steps/epoch: {steps_per_epoch} "
          f"({steps_per_epoch * S * args.batch_per_domain:,} samples/epoch)")

    # ---------------- model / optimizer ----------------
    model = make_backbone(
        args.backbone, num_classes=num_classes, flowstats_input_size=44, ppi_input_channels=3,
    ).to(device)
    if args.init_ckpt:  # start from the static source model (A5d: same start as static), not from scratch
        ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'] if 'model_state_dict' in ck else ck)
        print(f"  init from {args.init_ckpt}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    ensembler = StableEnsembler(args.n_s, args.n_e, args.r, args.tau)
    start_epoch = 1
    best_fallback = None  # (val_loss, epoch, state) if valley never found
    history = []

    if state_path.exists():
        print(f"Resuming from {state_path}")
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        optimizer.load_state_dict(st['optimizer'])
        ensembler.load_state_dict(st['ensembler'])
        start_epoch = st['epoch'] + 1
        best_fallback = st['best_fallback']
        history = st['history']
        np.random.set_state(st['np_rng'])
        torch.set_rng_state(st['torch_rng'])
        print(f"  resumed at epoch {start_epoch}, "
              f"t_s={ensembler.t_s}, merged={len(ensembler.merged_epochs)}")

    epoch_rng = np.random.RandomState(args.seed + 1000)
    # fast-forward the epoch sampler so resume reproduces the same batches
    for _ in range(start_epoch - 1):
        epoch_rng.randint(0, 2 ** 31 - 1)

    # ---------------- config.json (run_inference.py compatible) ----------------
    config = {
        'EXPERIMENT_NAME': args.exp_name,
        'USE_MULTIMODAL': True,
        'BACKBONE': args.backbone,
        'INIT_CKPT': args.init_ckpt,
        'MODEL_PARAMS': {'lambda_rgl': 0.0, 'lambda_grl_gamma': 10},
        'BATCH_SIZE': S * args.batch_per_domain,
        'LEARNING_RATE': args.lr,
        'WEIGHT_DECAY': args.weight_decay,
        'NUM_EPOCHS': args.num_epochs,
        'SEED': args.seed,
        'TRAIN_DATA_FRAC': 1.0,
        'TRAIN_PER_EPOCH_DATA_FRAC': args.per_epoch_frac,
        'VAL_DATA_FRAC': args.val_frac,
        'UNIALIGN': {
            'paper': 'wang2026unialign (arXiv:2605.17575)',
            'source_domains': '7 collection days of WEEK-2022-%02d '
                              '(from TIME_FIRST in train.parquet)' % args.week,
            'alpha': args.alpha,
            'label_smoothing': args.label_smoothing,
            'batch_per_domain': args.batch_per_domain,
            'ensembling': {'n_s': args.n_s, 'n_e': args.n_e,
                           'r': args.r, 'tau': args.tau},
            'alignment_features': 'mlp_shared output (D=600)',
        },
    }
    with open(exp_path / 'config.json', 'w') as fh:
        json.dump(config, fh, indent=4)

    # ---------------- training loop ----------------
    stop_reason = 'max_epochs'
    for epoch in range(start_epoch, args.num_epochs + 1):
        t0 = time.time()
        batch_seed = epoch_rng.randint(0, 2 ** 31 - 1)
        batches = build_epoch_batches(
            train_ds.domain_indices, steps_per_epoch, args.batch_per_domain,
            np.random.RandomState(batch_seed))
        loader = DataLoader(train_ds, batch_sampler=batches,
                            num_workers=args.num_workers, pin_memory=not args.mock)

        model.train()
        model.set_epoch(epoch - 1)
        sums = dict(ce=0.0, mean=0.0, cov=0.0, acc=0.0)
        for inputs, labels in loader:
            labels = labels.to(device).long()
            inputs = [x.to(device) for x in inputs]
            out = model(inputs)
            logits, feats = out['class_preds'], out['features']
            ce = F.cross_entropy(logits, labels,
                                 label_smoothing=args.label_smoothing)
            l_mean, l_cov = alignment_loss(feats, S, args.batch_per_domain)
            loss = ce + args.alpha * (l_mean + l_cov)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums['ce'] += ce.item()
            sums['mean'] += l_mean.item()
            sums['cov'] += l_cov.item()
            sums['acc'] += (logits.argmax(1) == labels).float().mean().item()

        n = len(batches)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append(dict(epoch=epoch, ce=sums['ce'] / n,
                            l_mean=sums['mean'] / n, l_cov=sums['cov'] / n,
                            train_acc=100 * sums['acc'] / n,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"Epoch {epoch:3d}/{args.num_epochs} | "
              f"CE {sums['ce']/n:.4f} L_mean {sums['mean']/n:.4f} "
              f"L_cov {sums['cov']/n:.4f} | train_acc {100*sums['acc']/n:.2f}% | "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.2f}% | "
              f"{time.time()-t0:.0f}s", flush=True)

        state = _cpu_state(model)
        if best_fallback is None or val_loss < best_fallback[0]:
            best_fallback = (val_loss, epoch, state)

        overfit = ensembler.step(epoch, state, val_loss)
        if ensembler.t_s is not None and len(ensembler.merged_epochs) == \
                (args.n_s - args.n_e):
            print(f"  [ensembling] flat valley found: t_s=epoch {ensembler.t_s}, "
                  f"gamma={ensembler.gamma:.4f}", flush=True)

        # rolling resume state (atomic write, keep only the latest)
        tmp = state_path.with_suffix('.pth.tmp')
        torch.save({
            'model': state, 'optimizer': optimizer.state_dict(),
            'ensembler': ensembler.state_dict(), 'epoch': epoch,
            'best_fallback': best_fallback, 'history': history,
            'np_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
        }, tmp)
        tmp.replace(state_path)

        if overfit:
            stop_reason = f'overfit_detected_epoch_{epoch}'
            print(f"  [ensembling] overfit point t_e reached at epoch {epoch}; "
                  f"stopping.", flush=True)
            break

    # ---------------- final model ----------------
    if ensembler.theta is not None:
        final_state = ensembler.theta
        origin = (f"UniAlign ensemble: t_s={ensembler.t_s}, "
                  f"merged epochs {ensembler.merged_epochs}")
    else:
        print("WARNING: flat valley never detected; falling back to "
              "best-validation checkpoint (paper gives no prescription here).")
        final_state = best_fallback[2]
        origin = f"fallback best-val epoch {best_fallback[1]}"

    model.load_state_dict(final_state)
    model.to(device)
    val_loss, val_acc = evaluate(model, val_loader, device)
    print(f"Final ({origin}): val_loss {val_loss:.4f} val_acc {val_acc:.2f}%")

    torch.save({
        'epoch': ensembler.t_s if ensembler.t_s is not None else best_fallback[1],
        'model_state_dict': final_state,
        'val_acc': val_acc,
        'unialign': {'origin': origin, 'stop_reason': stop_reason,
                     'merged_epochs': ensembler.merged_epochs,
                     'history': history},
    }, weights_dir / 'best_model.pth')
    print(f"Saved {weights_dir / 'best_model.pth'}")

    if state_path.exists():
        state_path.unlink()  # prune the rolling checkpoint on success

    if args.mock:
        # verify inference-side loading works on the artifact we just wrote
        from temporal_generalization import load_model_from_checkpoint
        m = load_model_from_checkpoint(weights_dir / 'best_model.pth',
                                       exp_path / 'config.json',
                                       num_classes, device='cpu')
        x = (torch.randn(4, 3, 30), torch.randn(4, 44))
        out = m(x)
        assert out['class_preds'].shape == (4, num_classes)
        print("MOCK OK: artifact loads through temporal_generalization."
              "load_model_from_checkpoint and runs forward.")


if __name__ == '__main__':
    main()
