"""Characterize the temporal distribution of the WFlib/Proteus TemporalDrift set
BEFORE choosing a backbone feature representation.

Three questions:
  1. Label shift  - does the class prior move across day14..day270? (L1/KL vs train)
  2. Covariate shift - do raw trace statistics (length, duration, up/down ratio,
     inter-arrival timing, bursts) drift over time?
  3. Is drift global or discrete/per-class? - fit a cheap classifier on the day-0
     train split, freeze, evaluate macro-F1 + accuracy at each forward day, and
     look at the per-class F1 trajectory (teleportation => a few classes collapse
     while most hold, rather than a uniform global slide).

CPU-only, subsampled. Writes a stats table (stdout + json) and a 4-panel figure.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/home/anatbr/dataset/wf_temporal/TemporalDrift")
OUT = ROOT / "figs" / "wf_temporal"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "day14", "day30", "day90", "day150", "day270"]
DAYS = {"train": 0, "valid": 0, "day14": 14, "day30": 30, "day90": 90,
        "day150": 150, "day270": 270}
SEED = 42
SUBSAMPLE = 8000          # rows per split for feature/classifier work
NBINS_TIME = 25           # coarse TAM-like time bins per direction
rng = np.random.default_rng(SEED)


def trace_features(X):
    """Per-trace aggregates + a coarse direction/time histogram (TAM-lite).
    X: [n, L] with value = direction * timestamp(sec)."""
    n = X.shape[0]
    absX = np.abs(X)
    sign = np.sign(X)
    nz = X != 0
    n_cells = nz.sum(axis=1).astype(np.float64)
    n_up = (sign > 0).sum(axis=1).astype(np.float64)
    n_down = (sign < 0).sum(axis=1).astype(np.float64)
    duration = absX.max(axis=1)
    updown = n_up / np.maximum(n_down, 1.0)
    # inter-arrival timing over the active prefix (approx via successive |t| diffs)
    aggr = np.zeros((n, 8), dtype=np.float64)
    tam = np.zeros((n, 2 * NBINS_TIME), dtype=np.float64)
    for i in range(n):
        row = X[i]
        active = row[row != 0]
        t = np.abs(active)
        d = np.sign(active)
        if t.size > 1:
            iat = np.diff(t)
            iat = iat[iat >= 0]
            iat_mean = iat.mean() if iat.size else 0.0
            iat_std = iat.std() if iat.size else 0.0
        else:
            iat_mean = iat_std = 0.0
        # direction runs (bursts)
        if d.size:
            flips = np.sum(d[1:] != d[:-1])
        else:
            flips = 0
        dur = t.max() if t.size else 0.0
        aggr[i] = [n_cells[i], n_up[i], n_down[i], updown[i], dur,
                   iat_mean, iat_std, flips]
        # TAM-lite: fraction of up/down cells falling in each time bin
        if t.size and dur > 0:
            binidx = np.minimum((t / dur * NBINS_TIME).astype(int), NBINS_TIME - 1)
            for b, dd in zip(binidx, d):
                tam[i, b if dd > 0 else NBINS_TIME + b] += 1.0
            tam[i] /= max(t.size, 1)
    feats = np.concatenate([aggr, tam], axis=1)
    return aggr, feats


def load_split(name, sub=None):
    d = np.load(DATA / f"{name}.npz")
    X, y = d["X"], d["y"].astype(int).ravel()
    d.close()
    if sub is not None and len(y) > sub:
        idx = rng.choice(len(y), sub, replace=False)
        X, y = X[idx], y[idx]
    return X.astype(np.float32), y


print("loading label priors (full)...")
priors = {}
counts_full = {}
for s in SPLITS:
    d = np.load(DATA / f"{s}.npz")
    y = d["y"].astype(int).ravel()
    d.close()
    nc = 102
    c = np.bincount(y, minlength=nc).astype(np.float64)
    priors[s] = c / c.sum()
    counts_full[s] = int(c.sum())
train_prior = priors["train"]


def kl(p, q, eps=1e-9):
    p = p + eps; q = q + eps
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


label_l1 = {s: float(np.abs(priors[s] - train_prior).sum()) for s in SPLITS}
label_kl = {s: kl(priors[s], train_prior) for s in SPLITS}

print("computing trace features per split (subsampled)...")
aggr_by, feat_by, y_by = {}, {}, {}
for s in SPLITS:
    X, y = load_split(s, SUBSAMPLE)
    aggr, feats = trace_features(X)
    aggr_by[s], feat_by[s], y_by[s] = aggr, feats, y
    print(f"  {s}: feats {feats.shape}")
    del X

AGG_NAMES = ["n_cells", "n_up", "n_down", "up/down", "duration",
             "iat_mean", "iat_std", "flips"]

# covariate drift: standardized mean shift of each aggregate vs train
train_agg_mean = aggr_by["train"].mean(0)
train_agg_std = aggr_by["train"].std(0) + 1e-9
cov_drift = {s: ((aggr_by[s].mean(0) - train_agg_mean) / train_agg_std).tolist()
             for s in SPLITS}

print("fitting cheap classifier on day-0 train, evaluating forward...")
scaler = StandardScaler().fit(feat_by["train"])
clf = LogisticRegression(max_iter=300, C=1.0, multi_class="multinomial",
                         n_jobs=-1)
clf.fit(scaler.transform(feat_by["train"]), y_by["train"])

perf = {}
per_class_f1 = {}
for s in SPLITS:
    Xt = scaler.transform(feat_by[s])
    pred = clf.predict(Xt)
    perf[s] = {"acc": float(accuracy_score(y_by[s], pred)),
               "macro_f1": float(f1_score(y_by[s], pred, average="macro",
                                          labels=np.arange(102), zero_division=0))}
    per_class_f1[s] = f1_score(y_by[s], pred, average=None,
                               labels=np.arange(102), zero_division=0)
    print(f"  {s:8s} day={DAYS[s]:>3}  acc={perf[s]['acc']:.3f}  "
          f"macroF1={perf[s]['macro_f1']:.3f}  L1(prior)={label_l1[s]:.3f}")

# ---- figure ----
fwd = ["day14", "day30", "day90", "day150", "day270"]
xd = [DAYS[s] for s in fwd]
fig, ax = plt.subplots(2, 2, figsize=(12, 8))

ax[0, 0].plot(xd, [label_l1[s] for s in fwd], "o-", color="#8e44ad")
ax[0, 0].set_title("Label-prior drift vs day-0 (L1)")
ax[0, 0].set_xlabel("days since training"); ax[0, 0].set_ylabel("L1 distance")
ax[0, 0].grid(alpha=0.3)

for j, nm in enumerate(AGG_NAMES):
    ax[0, 1].plot(xd, [cov_drift[s][j] for s in fwd], "o-", label=nm, lw=1.3)
ax[0, 1].set_title("Covariate drift of raw trace stats (z vs day-0)")
ax[0, 1].set_xlabel("days since training"); ax[0, 1].set_ylabel("std devs from day-0 mean")
ax[0, 1].legend(fontsize=7, ncol=2); ax[0, 1].grid(alpha=0.3)

ax[1, 0].plot(xd, [perf[s]["acc"] for s in fwd], "o-", color="#c0392b", label="accuracy")
ax[1, 0].plot(xd, [perf[s]["macro_f1"] for s in fwd], "s-", color="#145a32", label="macro-F1")
ax[1, 0].axhline(perf["valid"]["acc"], ls="--", color="#c0392b", alpha=0.5, label="day-0 valid acc")
ax[1, 0].set_title("Frozen cheap-classifier degradation (day-0 -> forward)")
ax[1, 0].set_xlabel("days since training"); ax[1, 0].set_ylabel("score")
ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3)

# per-class F1 trajectories: global slide vs discrete teleportation
base = per_class_f1["day14"]
end = per_class_f1["day270"]
drop = base - end
order = np.argsort(drop)[::-1]
ax[1, 1].plot(range(102), base[order], ".", ms=4, color="#2980b9", label="day14 F1")
ax[1, 1].plot(range(102), end[order], ".", ms=4, color="#e67e22", label="day270 F1")
ax[1, 1].set_title("Per-class F1 (sorted by day14->day270 drop)")
ax[1, 1].set_xlabel("class (sorted)"); ax[1, 1].set_ylabel("F1")
ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "wf_temporal_distribution.png", dpi=150)
print(f"saved {OUT/'wf_temporal_distribution.png'}")

# teleportation summary
frac_big_drop = float(np.mean(drop > 0.3))
frac_stable = float(np.mean(np.abs(drop) < 0.1))
summary = {
    "counts": counts_full,
    "label_l1": label_l1, "label_kl": label_kl,
    "cov_drift_z": cov_drift, "agg_names": AGG_NAMES,
    "perf": perf,
    "teleportation": {
        "frac_classes_drop_gt_0.3": frac_big_drop,
        "frac_classes_stable_lt_0.1": frac_stable,
        "mean_drop": float(drop.mean()), "max_drop": float(drop.max()),
    },
}
with open(OUT / "wf_temporal_distribution.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary["teleportation"], indent=2))
print(f"saved {OUT/'wf_temporal_distribution.json'}")
