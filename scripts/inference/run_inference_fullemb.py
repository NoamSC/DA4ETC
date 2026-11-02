#!/usr/bin/env python
"""Frozen-source vanilla inference that keeps the embeddings of EVERY sampled row.

run_inference.py --method vanilla computes the 600-d features of all rows of the 10%
week sample but saves only a 1/10 subsample (embedding_indices). The lab-labels study
needs the full sample as its recording pool, so this wrapper re-runs the exact same
loader + model (run_inference.run_vanilla, temporal_generalization.create_week_loader,
same seed / frac / batch size / workers / norm stats) and saves all embeddings.

Each week is checked against the existing subsampled run before it is kept:
  true_labels identical; pred agreement reported; embeddings at embedding_indices
  compared with the stored ones (max abs diff reported).

OUT (per week): <out>/emb_WEEK-2022-NN.npy   float16 [n_rows, 600]  (memory-mappable)
                <out>/WEEK-2022-NN.npz       true_labels, pred_labels, embedding_indices
                                             (copied from the reference run), check dict
RUN (GPU): CESNET_NORM_STATS=normalization_stats_clipmask.npz \
           python scripts/inference/run_inference_fullemb.py --week 17
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/inference'))
import run_inference as RI                   # noqa: E402  (its own sys.path bootstrap)
import numpy as np                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--experiment_dir', default='exps/cesnet_mm_repro_w16_nw2')
    ap.add_argument('--train_week', default='WEEK-2022-16')
    ap.add_argument('--checkpoint_name', default='best_model.pth')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--ref_dir', default='results/inference/cesnet_mm_repro_w16_vanilla')
    ap.add_argument('--output_dir', default='results/inference/cesnet_mm_repro_w16_fullemb')
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    assert os.environ.get('CESNET_NORM_STATS') == 'normalization_stats_clipmask.npz', \
        'set CESNET_NORM_STATS=normalization_stats_clipmask.npz (as infer_repro_w16.slurm)'

    name = f'WEEK-2022-{a.week:02d}'
    out = ROOT / a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    f_emb, f_npz = out / f'emb_{name}.npy', out / f'{name}.npz'
    if f_emb.exists() and f_npz.exists():
        print(f'{name}: exists, skip')
        return

    dataset_root = Path(a.dataset_root)
    label_mapping, num_classes = RI.load_label_mapping(dataset_root)
    exp = ROOT / a.experiment_dir
    ckpt = exp / a.train_week / 'weights' / a.checkpoint_name
    cfg = exp / a.train_week / 'config.json'
    use_mm = json.load(open(cfg)).get('USE_MULTIMODAL', True)
    model = RI.load_model_from_checkpoint(ckpt, cfg, num_classes, a.device)
    loader = RI.create_week_loader(dataset_root / name, label_mapping,
                                   batch_size=a.batch_size, num_workers=a.num_workers,
                                   data_sample_frac=a.data_sample_frac, seed=a.seed,
                                   use_multimodal=use_mm)
    true, pred, _, emb = RI.run_vanilla(model, loader, a.device)

    ref = np.load(ROOT / a.ref_dir / f'{name}.npz')
    eidx = ref['embedding_indices']
    check = dict(week=a.week, n_rows=int(len(true)),
                 true_labels_identical=bool(np.array_equal(true, ref['true_labels'])),
                 pred_agreement=float((pred == ref['pred_labels']).mean()),
                 emb_max_abs_diff_at_eidx=float(np.abs(emb[eidx] - ref['embeddings']).max()),
                 emb_max_abs=float(np.abs(ref['embeddings']).max()))
    print(name, check, flush=True)
    if not check['true_labels_identical']:
        raise SystemExit(f'{name}: row order differs from the reference run; not saved')

    tmp = out / f'.tmp_emb_{name}.npy'
    np.save(tmp, emb.astype(np.float16))
    os.replace(tmp, f_emb)
    np.savez(out / f'.tmp_{name}.npz', true_labels=ref['true_labels'],
             pred_labels=ref['pred_labels'], embedding_indices=eidx,
             check=json.dumps(check))
    os.replace(out / f'.tmp_{name}.npz', f_npz)


if __name__ == '__main__':
    main()
