#!/usr/bin/env python
"""Talk v3 item A.2 (QUIC): the paper's CESNET-QUICEXT-25 repair reference "fine-tuning on every labeled flow" (R4 / Fig. repair:
K = max, one session per app and week, fine-tune from quic_data.SRC_RUN = source_final, recordings from earlier weeks
accumulated with a one-week lag, frozen source prior with uniform pi_s = fq_by_prior.src_frozen_unif_s; 0.847 = 3-seed mean over
the last 12 weeks) extended to every forward week that has earlier recordings (2024-W43 onward; 2024-W42 has none).

Calls scripts/anatomy/b1_repair.run_net('ft', K=1000000, S=1, seed, weeks) unchanged; only its module-level output directory
OUT is pointed at talk_assets/v3/data/a_quic_ft (results/anatomy/quic/repair/ft_K1000000_S1_seed*.json are read, never written).
Output: talk_assets/v3/data/a_quic_ft/ft_K1000000_S1_seed<seed>.json (same format: per_week[w]['f1']['src_frozen_unif_s'])
Run (GPU): python talk_assets/v3/scripts/a_quic_ft_allweeks.py --seed 0 --weeks 2024-W43,...
"""
import argparse
import os
import sys

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import b1_repair as BR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--weeks', required=True)
a = ap.parse_args()
BR.OUT = f'{ROOT}/talk_assets/v3/data/a_quic_ft'
os.makedirs(BR.OUT, exist_ok=True)
BR.run_net('ft', 1000000, 1, a.seed, a.weeks.split(','), stop='acc')
