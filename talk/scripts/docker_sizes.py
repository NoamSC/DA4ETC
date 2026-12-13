"""docker-registry flows before vs. after its step, for the violin figure (frame 20).

Step week 27 (the paper's fit). Before = weeks 24-26, after = weeks 27-29: every docker-registry row of those weeks' test split
(CESNET-TLS-Year22_v2), as in talk_assets/scripts/a3_fig_flow_example.py. Each flow = its first 30 packets as signed sizes
(+ client->server, - server->client, 0 past the flow's end).
Output: talk/data/docker_sizes.npz (S = int16 [flows, 30], week = int8 [flows]).
Run (repo root, via SLURM): sbatch -J docker_sizes talk_assets/scripts/talk_cpu.slurm talk/scripts/docker_sizes.py
"""
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from a2_jump_taxonomy import padded  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
APP, STEP, NP = 'docker-registry', 27, 30

S, wk = [], []
for w in range(STEP - 3, STEP + 3):
    t = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=['PPI_SIZES', 'PPI_DIRECTIONS'], filters=[('APP', '=', APP)])
    S.append((padded(t['PPI_SIZES'], NP) * padded(t['PPI_DIRECTIONS'], NP)).astype(np.int16))
    wk.append(np.full(t.num_rows, w, np.int8))
    print(w, t.num_rows, flush=True)
S, wk = np.concatenate(S), np.concatenate(wk)
# a3 counted 18,070 flows before and 19,414 after
print('before', int((wk < STEP).sum()), 'after', int((wk >= STEP).sum()))
np.savez_compressed(f'{ROOT}/talk/data/docker_sizes.npz', S=S, week=wk)
