# Maintenance-strategies comparison — private closed-world dataset (anonymized)

Analogue of the CESNET `fig_maintenance_strategies.py`, for the third, proprietary closed-world
dataset (on-disk name `allot`; **never named in any figure**). Two panels = two source positions
(`early` ~ CESNET Week-1, `quarter` ~ Week-16).

## Outputs
- Figure: `figs/repair/fig_maintenance_strategies_allot.{png,pdf}`
- Generator: `scripts/analysis/fig_maintenance_strategies_allot.py`
- Per-curve means: `results/allot_maintenance/curve_means.json`
- Intermediates: `results/allot_maintenance/{signals,flags,ours,ours_k50,retrain_sparse,retrain_mid_w26,retrain_mid_w32}/`, `exps/allot_retrain_windows/`.

## Protocol
Identical eval rows across methods per window (`data_sample_frac=0.1, seed=42`, panel label mapping
-> the loader's per-file sampling is deterministic, so rows+order are bit-identical; verified by
asserting true-label identity vs the frozen-source npz). Metric = present-class macro-F1 (NaN-mean
over per-class F1 of classes with Ntrue>=30 in the window and f1_ref>0 at the reference window;
early ref=window 01, quarter=window 13). Same mask for all curves. Windows 21/22/36 empty; window 00
not inferred. Degraded = windows >=23 (natural Sep-2024 -> Feb/Mar-2025 domain gap); healthy = <23.

## Curves (all REAL - none fabricated)
- Deployed model: frozen source over every later window.
- DANN: ONE DANN-trained model per slice, evaluated FROZEN forward (not a per-window transductive
  diagonal, unlike CESNET) -> labelled just "DANN".
- CoTTA: continual TTA, bs256 (best variant; bs64 far worse: early .255/quarter .350).
- Retrain (sparse): per-window supervised models, union 116-class mapping, source-scale budget
  (train rows capped ~2.4M, 30 ep, Adam 3e-3), every 4th window (train w-1 -> deploy w), POINTS.
- Retrain mid-timeline: one mid retrain (window 26 early / 32 quarter) forward; deployed until then.
- Ours: BBSE entropy-residual monitor -> per-window multinomial LR head on frozen embeddings,
  K=10 current shots/flagged class.

## Key numbers (present-class macro-F1)
Whole-timeline means:
  Curve                early(n47)   quarter(n35)
  Deployed             0.586        0.554
  Retrain (sparse)     0.684(12pt)  0.676(9pt)
  Retrain mid-timeline 0.665        0.624
  DANN                 0.597        0.562
  CoTTA-bs256          0.392        0.431
  Ours (K=10)          0.564        0.526

By regime (Delta vs deployed):
                    early-healthy  early-degraded  quarter-healthy  quarter-degraded
  Deployed          0.675          0.526           0.698            0.518
  CoTTA-bs256        -0.242         -0.162          -0.153           -0.116
  Ours K=10         +0.001         -0.037          -0.008           -0.033
  Ours K=50         -0.001         -0.011          -0.009           +0.000
  Retrain (degraded windows): +0.086..+0.182 (early), +0.097..+0.207 (quarter)

Ours label budget: ~23-26k labels/panel/year at K=10 (early 25,990; quarter 22,540) ~ 1% of a
single full retrain (2.4M rows).

## Findings (honest)
1. Deployed collapses at the domain gap (healthy ~0.68-0.70 -> degraded ~0.52); the degradation IS
   recoverable and FEATURE-LEVEL: retraining lifts degraded windows +0.09..+0.21.
2. Global TTA does real harm: CoTTA-bs256 -0.24/-0.15 healthy, -0.16/-0.12 degraded (the paper's
   "global adaptation -> negative transfer", even more extreme than on CESNET). DANN ~neutral.
3. Ours AVOIDS negative transfer (does no harm on HEALTHY windows) but does NOT recover degraded:
   ~flat on healthy
   (+0.001/-0.008), slightly negative on degraded at cheap K=10 (-0.037/-0.033), approaching
   NEUTRAL at K=50 (quarter degraded +0.000, FINAL; early -0.011 on 15/28 degraded windows -- probe
   still filling, so 'neutral' is confirmed for quarter, indicative for early). NOTE K=50 buys
   3350-4050 labels/window (NOT few-shot). It does not beat deployed on degraded at either budget -- a
   FROZEN-HEAD PENALTY (linear head on frozen features is ~0.10 below the end-to-end network,
   visible in the head-everywhere "replace" variant on both healthy and degraded). Only retraining
   (updates features) recovers.
4. Drift heterogeneity: contrasts with CESNET where the SAME repair recovers (+0.079 W16/+0.193 W1)
   -- CESNET drift is teleportation in a still-separable space; Allot's multi-month shift degrades
   the features. The maintenance response must MATCH the drift type; the label-free BBSE monitor
   still correctly DETECTS the degradation and separates it from benign label-shift volatility:
   under viral label-shift STRESS the BBSE-corrected residual scores AUROC 0.890 (early) / 0.879
   (quarter) vs 0.710 / 0.793 uncorrected (the 'clean' AUROC=1.0 is trivial -- degraded windows
   simply have lower F1; FAR@90 is 0.26/0.32). It fires on exactly the windows (>=23) the repair
   cannot fix -> it tells the operator WHEN to retrain. See results/allot_monitor_v01/ and the
   (re-anonymized) monitor figure.

## "Ours" method adaptations from the CESNET recipe (disclosed; full trail in STATUS.md)
The verbatim CESNET config transfers poorly to Allot; four empirically-motivated corrections:
- Bleed-matched detector (DECOUPLE): buy labels/train head at high recall (v5), override deployed
  only at high precision (v4, bleed ~0.11 ~ CESNET 0.085). v5 alone over-flags (bleed 0.24) and
  routes healthy classes to the weaker head (-0.02 healthy harm).
- Source EVICTION: cap a drifted class's stale 150 healthy source samples to 20 (CESNET paid_evict).
- FRESH head fit (max_iter=300, not the --fast warm-start-30, which underfits under strong drift).
- PAID BANK OFF: accumulated paid shots fill with healthy-mode false-alarm shots that re-pollute
  the head; current-window shots only.
(An internal large-label diagnostic suggested the head reaches a higher ceiling, but it was
train/test-IID on a 60/class store and is NOT a rigorous/reproducible bound -- omitted from claims.
The reproducible full-window result is finding #3: the head's ceiling is ~deployed-level.)

## Caveats
- Retrain curve is SPARSE (every 4th window; source-scale budget), plotted as POINTS. It trains
  on window w-1 and evaluates on window w -- an OPTIMISTIC one-window (~few-day) lag (the freshest
  possible retrain); a realistic retrain cadence would lag more, so the retrain curve is an upper
  reference. (Independently audited PASS for protocol fairness: eval-row identity 0 mismatches,
  matched present-class mask, union->panel preds counted as misses, K=10 shots held out of eval.)
- DANN = one frozen model per slice (not a per-window diagonal).
- Ours eval excludes the <=10 held-out current shots per repairable class-window (negligible).
- Detector thresholds transferred from CESNET W16 by healthy-cell quantile
  (results/allot_maintenance/flags/<panel>_thresholds.json); v2/v3/v5 calibrate on all-fwd healthy
  cells, v4 gate on the first 12 fwd windows (faithful to the CESNET builders).
- Embeddings = frozen-source 600-d mlp_shared; data_sample_frac=0.1/window.
- K=50 probe (ours_k50/) was near-complete at writing (34 win of 47 early/35 quarter): quarter
  degraded +0.000 is final; early -0.011 (n=15 degraded) still filling; plateau-at-neutral holds.

## Anonymization
No occurrence of the real dataset name in the figure: suptitle "Closed-world dataset (anonymized)",
panel titles "Early source"/"Quarter source", neutral axis/legend text. On-disk names retain allot.
