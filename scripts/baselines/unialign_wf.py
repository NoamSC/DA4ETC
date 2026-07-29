#!/usr/bin/env python
"""
UniAlign train-better-once baseline for the WF TemporalDrift frozen-source
benchmark. WF port of scripts/baselines/unialign_train.py
(wang2026unialign): same domain-alignment fine-tuning (L = L_CE-LS +
alpha*(L_mean+L_cov)) + stable model ensembling, reusing that module's
alignment_loss / StableEnsembler / build_epoch_batches / evaluate.

Source domains: UniAlign needs S>1 labeled source domains. CESNET used the 7
collection-days inside week-16. The WF/Proteus day-0 cache carries no
collection-session metadata (a single capture), so the S=5 source domains here
are KMeans PSEUDO-DOMAINS over the day-0 encoder embeddings
(results/inference/wf_day0_vanilla/train.npz, row-aligned with WFDataset("train")).
This is a documented deviation: genuinely different feature sub-populations to
align over, not real collection conditions.

Output: exps/<exp_name>/best_model.pth in the WF checkpoint format ({"model":
state_dict}) so scripts/inference/infer_wf_temporal.py --method vanilla
consumes it unchanged (run that afterwards to emit the forward-day npz files).

Usage:
    python scripts/baselines/unialign_wf.py --exp_name wf_unialign
    python scripts/inference/infer_wf_temporal.py \
        --ckpt exps/wf_unialign/best_model.pth --method vanilla --run_name wf_unialign
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from models.multimodal_wf import Multimodal_WF
from train_wf_temporal import WFDataset, NUM_CLASSES, CACHE
from training.utils import set_seed
# reuse the CESNET UniAlign machinery verbatim (backbone-agnostic pieces)
from unialign_train import (alignment_loss, StableEnsembler, build_epoch_batches,
                            _cpu_state, evaluate)


class DomainWFDataset(WFDataset):
    """WFDataset("train") with a per-row KMeans pseudo-domain id and
    domain_indices (list of index arrays), matching DayDomainParquetDataset's
    interface for build_epoch_batches."""

    def __init__(self, split, domain_emb, n_domains, seed):
        super().__init__(split)
        Z = StandardScaler().fit_transform(domain_emb)
        km = KMeans(n_clusters=n_domains, random_state=seed, n_init=10)
        self.domain_ids = km.fit_predict(Z).astype(np.int64)
        self.domain_indices = [np.flatnonzero(self.domain_ids == d)
                               for d in range(n_domains)]
        self.domain_days = [f"kmeans-cluster-{d}" for d in range(n_domains)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exp_name', default='wf_unialign')
    p.add_argument('--vanilla_emb',
                   default='results/inference/wf_day0_vanilla/train.npz',
                   help='day-0 embeddings (row-aligned with WFDataset("train")) for domain clustering')
    p.add_argument('--n_domains', type=int, default=5)
    p.add_argument('--num_epochs', type=int, default=40)
    p.add_argument('--batch_per_domain', type=int, default=64)   # paper Sec. IV-A
    p.add_argument('--max_steps', type=int, default=60)
    p.add_argument('--lr', type=float, default=2e-3)             # WF source parity
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--alpha', type=float, default=0.5)           # paper
    p.add_argument('--label_smoothing', type=float, default=0.1)  # paper
    p.add_argument('--n_s', type=int, default=10)                # paper
    p.add_argument('--n_e', type=int, default=5)                 # paper
    p.add_argument('--r', type=float, default=1.1)               # paper
    p.add_argument('--tau', type=float, default=0.01)            # paper
    p.add_argument('--seq_len', type=int, default=5000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--val_batch_size', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    S = args.n_domains

    exp_path = Path('exps') / args.exp_name
    weights_dir = exp_path / 'weights'
    weights_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: pseudo-domains over day-0 embeddings ----
    emb = np.load(_root / args.vanilla_emb)['embeddings']
    train_ds = DomainWFDataset('train', emb, S, args.seed)
    assert len(train_ds) == emb.shape[0], \
        f"embedding/dataset row mismatch: {emb.shape[0]} vs {len(train_ds)}"
    for d, idx in enumerate(train_ds.domain_indices):
        print(f"  domain {d}: {len(idx):,} flows")
    val_loader = DataLoader(WFDataset('valid'), batch_size=args.val_batch_size,
                            shuffle=False, num_workers=min(args.num_workers, 2))

    min_dom = min(len(idx) for idx in train_ds.domain_indices)
    steps_per_epoch = max(1, min(args.max_steps, min_dom // args.batch_per_domain))
    print(f"S={S} domains, steps/epoch={steps_per_epoch} "
          f"({steps_per_epoch * S * args.batch_per_domain:,} samples/epoch); "
          f"smallest domain {min_dom}")

    # ---- model / optimizer ----
    model = Multimodal_WF(num_classes=NUM_CLASSES, flowstats_input_size=8,
                          ppi_input_channels=2, seq_len=args.seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    ensembler = StableEnsembler(args.n_s, args.n_e, args.r, args.tau)
    best_fallback = None
    history = []
    epoch_rng = np.random.RandomState(args.seed + 1000)

    config = {
        'EXPERIMENT_NAME': args.exp_name, 'BACKBONE': 'multimodal_wf',
        'NUM_CLASSES': NUM_CLASSES, 'LEARNING_RATE': args.lr,
        'WEIGHT_DECAY': args.weight_decay, 'NUM_EPOCHS': args.num_epochs,
        'SEED': args.seed,
        'UNIALIGN': {
            'paper': 'wang2026unialign (arXiv:2605.17575)',
            'source_domains': f'{S} KMeans pseudo-domains over day-0 embeddings '
                              '(WF has no collection-day metadata)',
            'alpha': args.alpha, 'label_smoothing': args.label_smoothing,
            'batch_per_domain': args.batch_per_domain,
            'ensembling': {'n_s': args.n_s, 'n_e': args.n_e, 'r': args.r, 'tau': args.tau},
            'alignment_features': 'mlp_shared output (D=225)',
        },
    }
    with open(exp_path / 'config.json', 'w') as fh:
        json.dump(config, fh, indent=4)

    # ---- training loop ----
    stop_reason = 'max_epochs'
    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        batch_seed = epoch_rng.randint(0, 2 ** 31 - 1)
        batches = build_epoch_batches(train_ds.domain_indices, steps_per_epoch,
                                      args.batch_per_domain,
                                      np.random.RandomState(batch_seed))
        loader = DataLoader(train_ds, batch_sampler=batches,
                            num_workers=args.num_workers, pin_memory=True)
        model.train(); model.set_epoch(epoch - 1)
        sums = dict(ce=0.0, mean=0.0, cov=0.0, acc=0.0)
        for inputs, labels in loader:
            labels = labels.to(device).long()
            inputs = [x.to(device) for x in inputs]
            out = model(inputs)
            logits, feats = out['class_preds'], out['features']
            ce = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
            l_mean, l_cov = alignment_loss(feats, S, args.batch_per_domain)
            loss = ce + args.alpha * (l_mean + l_cov)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            sums['ce'] += ce.item(); sums['mean'] += l_mean.item()
            sums['cov'] += l_cov.item()
            sums['acc'] += (logits.argmax(1) == labels).float().mean().item()

        n = len(batches)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append(dict(epoch=epoch, ce=sums['ce'] / n, l_mean=sums['mean'] / n,
                            l_cov=sums['cov'] / n, train_acc=100 * sums['acc'] / n,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"Epoch {epoch:3d}/{args.num_epochs} | CE {sums['ce']/n:.4f} "
              f"L_mean {sums['mean']/n:.4f} L_cov {sums['cov']/n:.4f} | "
              f"train_acc {100*sums['acc']/n:.2f}% | val_loss {val_loss:.4f} "
              f"val_acc {val_acc:.2f}% | {time.time()-t0:.0f}s", flush=True)

        state = _cpu_state(model)
        if best_fallback is None or val_loss < best_fallback[0]:
            best_fallback = (val_loss, epoch, state)
        overfit = ensembler.step(epoch, state, val_loss)
        if ensembler.t_s is not None and len(ensembler.merged_epochs) == (args.n_s - args.n_e):
            print(f"  [ensembling] flat valley found: t_s=epoch {ensembler.t_s}, "
                  f"gamma={ensembler.gamma:.4f}", flush=True)
        if overfit:
            stop_reason = f'overfit_detected_epoch_{epoch}'
            print(f"  [ensembling] overfit point reached at epoch {epoch}; stopping.", flush=True)
            break

    # ---- final model ----
    if ensembler.theta is not None:
        final_state = ensembler.theta
        origin = f"UniAlign ensemble: t_s={ensembler.t_s}, merged {ensembler.merged_epochs}"
    else:
        print("WARNING: flat valley never detected; falling back to best-val checkpoint.")
        final_state = best_fallback[2]
        origin = f"fallback best-val epoch {best_fallback[1]}"

    model.load_state_dict(final_state); model.to(device)
    val_loss, val_acc = evaluate(model, val_loader, device)
    print(f"Final ({origin}): val_loss {val_loss:.4f} val_acc {val_acc:.2f}%")

    # WF checkpoint format expected by infer_wf_temporal.load_model
    torch.save({'model': final_state, 'val_acc': val_acc,
                'unialign': {'origin': origin, 'stop_reason': stop_reason,
                             'merged_epochs': ensembler.merged_epochs}},
               weights_dir / 'best_model.pth')
    # also at exp root for convenience
    torch.save({'model': final_state}, exp_path / 'best_model.pth')
    print(f"Saved {weights_dir / 'best_model.pth'} and {exp_path / 'best_model.pth'}")


if __name__ == '__main__':
    main()
