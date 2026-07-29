#!/usr/bin/env python
"""Aggregate per-week feat25 parts (feat25_parts/wXX.npz) into the combined
onset_feat25_repro.npz [180 x nweek] per feature."""
import numpy as np
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
parts = ROOT / 'results/critics_repro/feat25_parts'
WEEKS = list(range(16, 53)); N = 180
files = {int(f.stem[1:]): f for f in parts.glob('w*.npz')}
missing = [w for w in WEEKS if w not in files]
if missing:
    print('MISSING weeks:', missing)
feats = list(np.load(next(iter(files.values())), allow_pickle=True)['feats'])
mats = {i: np.full((N, len(WEEKS)), np.nan) for i in range(len(feats))}
for j, w in enumerate(WEEKS):
    if w not in files:
        continue
    z = np.load(files[w], allow_pickle=True)
    for i in range(len(feats)):
        mats[i][:, j] = z[f'm{i}']
np.savez_compressed(ROOT/'results/critics_repro/onset_feat25_repro.npz',
                    weeks=np.array(WEEKS), feats=np.array(feats, dtype=object),
                    **{f'm{i}': mats[i] for i in range(len(feats))})
print('wrote onset_feat25_repro.npz from', len(files), 'weeks;', 'missing:', missing)
