#!/usr/bin/env python
"""Talk v3 item H (solution ladder): CESNET-QUICEXT-25 full fine-tune at K flows x 1 session per app per week, the cell the
paper's Fig. "repair" QUIC panel does not have (its fine-tune line starts at K=25). Calls scripts/anatomy/b1_repair.run_net('ft',
K, S=1, seed, last-12 weeks) unchanged: same recordings (record(..., seed) = the refit / scratch runs' draws), same fine-tune
hyperparameters as the paper's ft K=25 / K=100 / K=max points, frozen source prior variants in fq_by_prior. Only the output
directory OUT is redirected to talk_assets/v3/data/h_quic_ft (results/anatomy/quic/repair/ is not written).
Output: talk_assets/v3/data/h_quic_ft/ft_K<K>_S1_seed<seed>.json
Check: --K 25 --seed 0 --weeks 2025-W10,2025-W22 --outsub h_quic_ft_check reproduces the paper's ft_K25 seed-0 weeks.
Run (GPU): python talk_assets/v3/scripts/h_quic_ft.py --K 5 --seed 0
"""
import argparse
import json
import os
import sys

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import b1_repair as BR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--K', type=int, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--weeks', default=None, help='subset of the last 12 weeks (reproduction check)')
ap.add_argument('--outsub', default='h_quic_ft', help='output subdirectory of talk_assets/v3/data')
a = ap.parse_args()
BR.OUT = f'{ROOT}/talk_assets/v3/data/{a.outsub}'
os.makedirs(BR.OUT, exist_ok=True)
fq = json.load(open(f'{ROOT}/results/anatomy/quic/fq_weeks.json'))
BR.run_net('ft', a.K, 1, a.seed, a.weeks.split(',') if a.weeks else fq, stop='acc')
