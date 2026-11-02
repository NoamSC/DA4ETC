"""Inspect the WFlib 2-tab website-fingerprinting npz datasets.

Reports keys/shapes/dtypes, label structure (multi-tab -> multi-label?),
class balance, sequence-length stats, and any evidence of temporal ordering
(collection-time axis) we could use for a degradation-over-time split.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

DATA_DIR = Path("/home/anatbr/students/noamshakedc/datasets/wf_2tab")


def inspect(npz_path: Path):
    print(f"\n{'='*70}\n{npz_path.name}\n{'='*70}")
    d = np.load(npz_path, allow_pickle=True)
    print(f"keys: {list(d.keys())}")
    for k in d.keys():
        a = d[k]
        print(f"\n--- {k}: shape={a.shape} dtype={a.dtype} ---")
        if k.lower() in ("x", "data", "features"):
            # sequence stats: nonzero length per row
            sub = a[: min(len(a), 5000)]
            nz = (sub != 0).sum(axis=-1)
            print(f"  seq len (nonzero) over first {len(sub)}: "
                  f"min={nz.min()} med={np.median(nz):.0f} mean={nz.mean():.0f} max={nz.max()}")
            print(f"  value range: [{sub.min():.4f}, {sub.max():.4f}]")
            # direction*timestamp encoding? check sign + magnitude
            pos = sub[sub > 0]
            neg = sub[sub < 0]
            print(f"  #pos={pos.size} #neg={neg.size}")
            if pos.size:
                print(f"  pos magnitudes: min={pos.min():.5f} med={np.median(pos):.4f} max={pos.max():.3f}")
            if neg.size:
                print(f"  neg magnitudes: min={-neg.max():.5f} med={-np.median(neg):.4f} max={-neg.min():.3f}")
            # is the per-row sequence monotonically increasing in |t|? (timestamp evidence)
            row = np.abs(sub[0][sub[0] != 0])
            mono = np.all(np.diff(row) >= 0)
            print(f"  first row |values| monotonic non-decreasing: {mono}")
        elif k.lower() in ("y", "labels", "label"):
            if a.ndim == 1:
                vals, counts = np.unique(a, return_counts=True)
                print(f"  {len(vals)} unique labels; count min={counts.min()} med={np.median(counts):.0f} max={counts.max()}")
                print(f"  first 20 labels in file order: {a[:20]}")
            else:
                print(f"  multi-dim labels; per-row sums (first 10): {a[:10].sum(axis=-1) if a.dtype != object else 'object'}")
                if a.ndim == 2 and a.shape[1] <= 512:
                    # one/multi-hot?
                    row_sums = a.sum(axis=1)
                    print(f"  row-sum stats: min={row_sums.min()} med={np.median(row_sums)} max={row_sums.max()}"
                          f" -> {'multi-hot (k labels/instance)' if row_sums.max() > 1 else 'one-hot'}")
                    col = a.sum(axis=0)
                    print(f"  per-class instance counts: min={col.min()} med={np.median(col):.0f} max={col.max()}")
                else:
                    print(f"  first rows: {a[:3]}")
        else:
            print(f"  sample: {a.ravel()[:10]}")
    # temporal ordering evidence: are labels grouped/blocked in file order?
    if "y" in d:
        y = d["y"]
        y1 = y if y.ndim == 1 else y.argmax(axis=1)
        changes = (np.diff(y1.astype(float)) != 0).sum()
        print(f"\nlabel changes along file order: {changes} / {len(y1)-1} "
              f"(low => file sorted by class, no natural time order)")
    d.close()


for zname in ["closed_2tab.npz.zip", "open_2tab.npz.zip"]:
    zp = DATA_DIR / zname
    if not zp.exists():
        print(f"missing: {zp}")
        continue
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        print(f"\n{zname} contains: {names}")
        for n in names:
            if n.endswith(".npz") and not n.startswith("__MACOSX"):
                target = DATA_DIR / Path(n).name
                if not target.exists():
                    print(f"extracting {n} ...")
                    z.extract(n, DATA_DIR)
                    ext = DATA_DIR / n
                    if ext != target:
                        ext.rename(target)
                inspect(target)
