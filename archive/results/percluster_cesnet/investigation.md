# Per-cluster vs global-head repair on CESNET (mode-split hypothesis test)
Restricted to DEGRADED forward weeks (f1_ref-F1_true>0.15, Ntrue>=30). Present-class macro-F1 on a held-out 40% of each current week; identical eval set across methods. Purchased budget K=10 shots/degraded-class; source bank cap 150/class. Single seed (avg over weeks).

## week_16 (source WEEK-2022-16), 36 degraded weeks
### Study 1 — bimodality of degraded class-weeks
- degraded (class,week) pairs analyzed: 1466
- origin linear-probe AUC (source vs current): median 0.909, mean 0.867
- normalized centroid gap: median 0.53, mean 0.68
- **fraction genuinely TWO-MODED (AUC>0.90 AND gap>1.0): 0.20**

### Study 2/3 — present-class macro-F1 (degraded-week mean)
| method | macro-F1 | vs global |
|---|---|---|
| deployed (frozen softmax) | 0.694 | -0.008 |
| ncm_swap | 0.661 | -0.041 |
| source_only LR | 0.642 | -0.059 |
| purchased_only LR | 0.082 | -0.619 |
| **global_head (baseline)** | 0.702 |  |
| percluster K=4 | 0.697 | -0.005 |
| percluster K=8 | 0.694 | -0.008 |
| percluster K=16 | 0.689 | -0.012 |
| modesplit | 0.700 | -0.002 |
| oracle (current-supervised LR) | 0.777 | +0.075 |

Global-head gap to oracle: **+0.075** (headroom). Best per-cluster K=4: -0.005 vs global.

Study-2 control (identical current-train labels, head FORM only, isolates piecewise-linearity): global(=oracle) 0.777 | pcK8 -0.006 vs global (modesplit skipped here -- covered in Study-3).

## week_1 (source WEEK-2022-01), 51 degraded weeks
### Study 1 — bimodality of degraded class-weeks
- degraded (class,week) pairs analyzed: 5009
- origin linear-probe AUC (source vs current): median 0.994, mean 0.970
- normalized centroid gap: median 0.72, mean 0.84
- **fraction genuinely TWO-MODED (AUC>0.90 AND gap>1.0): 0.27**

### Study 2/3 — present-class macro-F1 (degraded-week mean)
| method | macro-F1 | vs global |
|---|---|---|
| deployed (frozen softmax) | 0.478 | -0.035 |
| ncm_swap | 0.490 | -0.024 |
| source_only LR | 0.372 | -0.141 |
| purchased_only LR | 0.317 | -0.196 |
| **global_head (baseline)** | 0.513 |  |
| percluster K=4 | 0.521 | +0.007 |
| percluster K=8 | 0.517 | +0.004 |
| percluster K=16 | 0.520 | +0.007 |
| modesplit | 0.525 | +0.012 |
| oracle (current-supervised LR) | 0.706 | +0.192 |

Global-head gap to oracle: **+0.192** (headroom). Best per-cluster K=4: +0.007 vs global.

Study-2 control (identical current-train labels, head FORM only, isolates piecewise-linearity): global(=oracle) 0.706 | pcK8 +0.006 vs global (modesplit skipped here -- covered in Study-3).

## Verdict
**Mode-split / per-cluster repair does NOT meaningfully beat the single global multinomial head on CESNET.**

- **week_16** (two-moded frac 0.20, median origin-AUC 0.91, median norm-gap 0.53): best per-cluster (K=4) LOSES to global by -0.005; modesplit -0.002. Oracle headroom over global = +0.075; the best local head captures only ~-3% of it.
- **week_1** (two-moded frac 0.27, median origin-AUC 0.99, median norm-gap 0.72): best per-cluster (K=4) BEATS global by +0.007; modesplit +0.012. Oracle headroom over global = +0.192; the best local head captures only ~6% of it.

**Why.** (1) Bimodality is limited: source vs current embeddings are usually linearly SEPARABLE (high origin-AUC) but the normalized centroid gap is <1 in the median, so the old/new modes OVERLAP relative to their spread -- only ~20-27% of degraded class-weeks are cleanly two-moded (compact, well-separated). (2) Study-2 control (identical current-train labels, only the head FORM changes) shows per-cluster within +-0.006 of the global head -- the frozen features are already globally near-linearly separable, so a local/piecewise linear head buys nothing. (3) The tiny week-1 win (modesplit +0.012) is single-seed noise next to the +0.192 oracle headroom: the bottleneck is the PAID BANK composition (source old-mode mass outweighs the K=10 new-mode shots) and the frozen features, NOT the global-vs-local head form. Splitting the head does not recover the headroom; buying more/current-week labels (what the oracle has) does. Not worth adding to the mechanism.
