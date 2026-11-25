#!/usr/bin/env python
"""Talk A4: 8 MNIST test digits above the same 8 digits in MNIST-M.

Data (downloaded, each in its own directory under talk_assets/data/a4_download/):
  MNIST test   https://ossci-datasets.s3.amazonaws.com/mnist/t10k-{images-idx3,labels-idx1}-ubyte.gz
  MNIST-M test https://github.com/liyxi/mnist-m/releases/download/data/mnist_m_test.pt.tar.gz (10,000 images generated from
               the MNIST test set in order; loaded with torch.load(weights_only=True), tensors only)
Same digits: the 10,000 labels must equal MNIST's in order (asserted); per shown image, the rank (of 10,000) of the same-index
MNIST digit by how well its stroke mask separates the MNIST-M colors is printed (separation; a noisy check, backgrounds have
their own edges); final check by eye on the figure.
Shown: the first test example of each digit 0-7.
Output: talk_assets/media/fig_mnistm.png
Run (repo root): python -I talk_assets/scripts/a4_fig_mnistm.py <mnist_dir> <mnistm_dir>
"""
import gzip
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

mn_dir, mm_dir = sys.argv[1], sys.argv[2]
OUT = '/home/anatbr/students/noamshakedc/da4etc/talk_assets/media/fig_mnistm.png'
with gzip.open(f'{mn_dir}/t10k-images-idx3-ubyte.gz') as f:
    X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
with gzip.open(f'{mn_dir}/t10k-labels-idx1-ubyte.gz') as f:
    y = np.frombuffer(f.read(), np.uint8, offset=8)
M, ym = torch.load(f'{mm_dir}/mnist_m_test.pt', weights_only=True)
M, ym = M.numpy(), ym.numpy()
print('MNIST', X.shape, 'MNIST-M', M.shape, M.dtype)
assert M.shape[:3] == (10000, 28, 28) and np.array_equal(ym, y), 'MNIST-M labels not in MNIST test order'


def separation(m, D):
    """MNIST-M strokes are the background inverted (|patch - digit|): with the true digit's stroke mask (D >= 128), pixel
    colors inside and outside the mask separate best. Returns, for every candidate digit in D, the distance between the mean
    color inside and outside the mask over the pooled within-mask color SD."""
    m = m.astype(np.float32).reshape(1, -1, 3)
    k = (D.reshape(len(D), -1) >= 128)[..., None]
    n_in, n_out = k.sum(1), (~k).sum(1)
    mu_in = (m * k).sum(1) / np.maximum(n_in, 1)
    mu_out = (m * ~k).sum(1) / np.maximum(n_out, 1)
    var = (((m - mu_in[:, None]) ** 2 * k).sum(1) + ((m - mu_out[:, None]) ** 2 * ~k).sum(1)) / m.shape[1]
    return np.linalg.norm(mu_in - mu_out, axis=1) / np.sqrt(var.sum(1) + 1e-6)


pick = [int(np.flatnonzero(y == d)[0]) for d in range(8)]
match = {}
for i in pick:
    s = separation(M[i], X)
    match[i] = int((s > s[i]).sum()) + 1                         # rank of the same-index MNIST digit among 10,000
print('picked test indices', pick, 'rank of the same-index MNIST digit by stroke-mask separation (1 = best of 10,000):', match)

plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(2, 8, figsize=(6, 1.85), gridspec_kw=dict(wspace=0.06, hspace=0.08))
for j, i in enumerate(pick):
    axs[0, j].imshow(X[i], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[1, j].imshow(M[i], interpolation='nearest')
for a in axs.flat:
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
axs[0, 0].set_ylabel('MNIST', rotation=0, ha='right', va='center', labelpad=6)
axs[1, 0].set_ylabel('MNIST-M', rotation=0, ha='right', va='center', labelpad=6)
fig.subplots_adjust(left=0.17, right=0.995, top=0.98, bottom=0.02)
fig.savefig(OUT, dpi=300)
Image.open(OUT).convert('RGB').save(OUT)
print('wrote', OUT)
