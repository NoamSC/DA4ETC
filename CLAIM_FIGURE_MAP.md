# Claim → figure map

*2026-07-04. For every load-bearing claim in the reframed story (`PAPER_SKELETON_V2.md`),
the best figure to support it, mapped to an existing figure or created this session.
Status: ✅ exists & good · 🆕 created this session · ⏳ pending (Allot) · 💡 optional.*

Legend for "figure": path under `figs/`.

---

## §1 — The problem: silent degradation under a hard label constraint

| # | Claim | Best figure | File | Status |
|---|---|---|---|---|
| C1 | Deployed models lose macro-F1 steadily over the year | maintenance curves (deployed line decays) | `repair/fig_maintenance_strategies.png` | ✅ 🆕 (rebuilt, real models) |
| C1b | Degradation is real in macro-F1 but hidden in micro-acc | temporal degradation curve | `fig_temporal_degradation_curve.png` | ✅ |
| C2 | ECH removes the cheap-label supply → label-efficiency is the binding constraint | *conceptual — no figure; state in prose.* The 2D frontier (C15) carries the "labels are the axis" point | `repair/fig_labels_vs_performance.png` | ✅ (indirect) |
| C3 | Global UDA/TTA cause negative transfer (accuracy ≤ do-nothing) | DANN/TTA vs vanilla over weeks + tab:nt_merged | `dann_vs_vanilla_acc_vs_week_future.png` | ✅ |

## §4 — Diagnosis: the degradation is discrete per-class drift

| # | Claim | Best figure | File | Status |
|---|---|---|---|---|
| C4 | Drift is discrete per-class teleportation, not continuous global | concept schematic + t-SNE teleportation examples | `fig_continuous_vs_discrete_drift.png`, `tsne_temporal_w16_16to52_{056_eset-edf,057_eset-edtd,049_docker-registry}.png` | ✅ |
| C5 | ~77% of degraded classes are step-like (80% of lost-F1 mass) | step-vs-ramp decomposition | `critics/fig_drift_anatomy.png` | ✅ |
| C6 | Onsets are **asynchronous** (a staircase across the year) | **onset-sorted drift heatmap** | `repair/fig_drift_onset_cesnet.png` (CESNET), `repair/fig_drift_onset_allot.png` (closed-world) | 🆕 both created this session |
| C7 | Global correction pays only when a global event exists | event-locked DANN (pre/post wk-10) | `critics/fig_alignment_event_locked.png` | ✅ |
| C8 | The break is feature shift, not benign label/volume shift | mirror effect / decomposition | `fig_mirror_effect_fwd.png`, `fig_combined_penalties_ref16.png` | ✅ |

## §5 — Method: detect, then repair only what broke

| # | Claim | Best figure | File | Status |
|---|---|---|---|---|
| C9 | BBSE entropy residual tracks hidden F1 (ρ=−0.988), silent under volume | per-class residual vs F1 scatter / entropy indicative | `fig_bbse_per_class_scatter.png`, `entropy_is_indicative.png` | ✅ |
| C10 | Detection: 2.8% FAR@90, 22× better than global feature-distance | isolation ROC / AUROC panel | `fig_isolation_A_roc_detection_fwd.png`, `fig_auroc_anomaly.png` | ✅ |
| C11 | Detector robust to benign label-shift severity | AUROC vs label-shift severity | `fig_isolation_auroc_vs_labelshift_fwd.png` (+ `_ood`, `_estimators_fwd`) | ✅ |
| C12 | Repair recovers degraded classes to near-original | per-class before/after | `fig_perclass_before_after_w16.png` | ✅ |
| C13 | Repair must be **routed** (linear-probe gap: head < deployed in-distribution, universal) | **routing rationale (2-panel)** | `repair/fig_routing_rationale.png` | 🆕 created this session |
| C14 | Region-death / detector hardening recovers deep breaks | region-occupancy monitor (graded vs binary) | `repair/fig_region_occupancy_monitor.png` | ✅ 🆕 |

## §6 — Results

| # | Claim | Best figure | File | Status |
|---|---|---|---|---|
| C15 | **Headline:** near-retrain accuracy at ~3–4 OoM fewer labels | 2D labels-vs-performance frontier | `repair/fig_labels_vs_performance.png` | 🆕 created this session |
| C16 | Ours holds near-flat / trends up while deployed decays; beats all sub-M-label baselines | maintenance strategies, both regimes | `repair/fig_maintenance_strategies.png` | ✅ 🆕 |
| C17 | Repair helps exactly where it acts (degraded class-weeks, year-end, usable classes) | where-it-matters (table primary; fig optional) | `repair/fig_where_it_matters.png` + tab:whereitmatters | ✅ |
| C18 | Second dataset (closed-world): same discrete drift + same detect-repair gains | closed-world maintenance figure | `repair/fig_maintenance_strategies_allot.png` | ⏳ pending (jobs running) |
| C19 | Closed-world drift is the same discrete per-class structure | onset heatmap (closed-world) | `repair/fig_drift_onset_allot.png` | ✅ 🆕 |

## Appendix / supporting

| # | Claim | Best figure | File | Status |
|---|---|---|---|---|
| C20 | Mechanism interpretability (a real teleport is a coherent latent jump) | SHAP / latent jump | `fig_shap_eset_edtd.png`, `fig_eset_edtd_latent_jump.png` | ✅ |
| C21 | Closed-world t-SNE external validation | anonymized t-SNE | `fig_tsne_closedworld_anon.png` | ✅ |
| C22 | Estimator choice is not load-bearing (BBSE/RLLS/EM within 0.03) | estimator-variants AUROC | `fig_isolation_auroc_vs_labelshift_estimators_fwd.png` | ✅ |

---

## Gaps closed this session
- 🆕 `fig_labels_vs_performance` — the 2D cost-benefit frontier (headline for the reframe).
- 🆕 `fig_drift_onset_cesnet` + `fig_drift_onset_allot` — onset-sorted heatmaps: the
  "asynchronous staircase" made visible, parallel across both datasets.
- 🆕 `fig_routing_rationale` — the linear-probe-gap justification for routing (new
  method nuance surfaced by the head-deficit investigation).

## Still open
- ⏳ `fig_maintenance_strategies_allot` (C18) — closed-world ours-vs-baseline; jobs running.
- 💡 Optional: a single "hero" schematic for §1 that fuses (silent decay) + (label wall
  from ECH) + (surgical fix) — only if a conceptual opener is wanted. Not required; the
  maintenance curve + frontier already carry §1.

## Claims that need NO figure (prose/table suffices)
- ECH label-cost argument (C2) — motivational prose.
- Negative-transfer magnitudes — tab:nt_merged is clearer than a plot.
- Where-it-matters exact numbers — table beats a figure (C17).
