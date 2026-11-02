#!/usr/bin/env python
"""Label-free DANN diagonal inference (Phase 2b F1): same as run_dann_diagonal_inference.py, but each
target week's model is the LAST training epoch (model_weights_epoch_50.pth) instead of best_model.pth.

The as-run best_model.pth was chosen by accuracy on the target week's labeled test rows (the scored
rows; trainer.py:448-458), which an operator without target labels cannot do. The last epoch of the
fixed 50-epoch schedule uses no target labels. Everything else (loader, 10% sample, seed 42, clip+mask
stats, output format) is the unchanged script.

RUN: CESNET_NORM_STATS=normalization_stats_clipmask.npz python scripts/inference/run_dann_diagonal_lastepoch.py \
       --experiment_dir exps/repro/dann_fwd_w16 --source_week 16 \
       --output_dir results/inference_repro/dann_fwd_w16_lastepoch_diagonal ...
ENV: DANN_CKPT_NAME (default model_weights_epoch_50.pth)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(ROOT / 'scripts/inference'))
import run_dann_diagonal_inference as RD          # noqa: E402 (its own path bootstrap)

CKPT_NAME = os.environ.get('DANN_CKPT_NAME', 'model_weights_epoch_50.pth')
_load = RD.load_model_from_checkpoint


def _load_last_epoch(ckpt, cfg, num_classes, device):
    alt = Path(ckpt).with_name(CKPT_NAME)
    if not alt.exists():
        raise FileNotFoundError(f'{alt} missing (label-free run must not fall back to best_model.pth)')
    print(f'    [label-free] loading {alt} (not {Path(ckpt).name})', flush=True)
    return _load(alt, Path(cfg), num_classes, device)


RD.load_model_from_checkpoint = _load_last_epoch

if __name__ == '__main__':
    RD.main()
