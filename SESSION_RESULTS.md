# Session results — for review

Generated 2026-06-30. Numbers below are pulled verbatim from the result JSONs (paths
given per section). This is a working doc for you to read and address; it is not
paper-bound. Three blocks: (1) the labeling-cost "big table", (2) the DANN
alignment-vs-retraining confound, (3) the QUIC monitor + all-flagged TLS repair that
feed the table.

---

## 1. The "big table" — labeling cost per year vs. mean macro-F1

Source: `results/labeling_cost/labeling_cost_per_year.json`
Generator: `scripts/analysis/labeling_cost_per_year.py`
In paper as `tab:labelcost` (Operational Paradigm section).

**FINAL STRUCTURE — split into two tables, no figure** (per your call: catalogue-mean
dilutes a per-class repair, so report where it acts; figure dropped, all info in tables).

**Table IV — quality where the repair acts** (do-nothing vs ours; `scripts/analysis/where_it_matters.py`):

| Metric | Week-1: nothing → ours | Week-16: nothing → ours |
|---|---|---|
| Mean F1 on degraded class-weeks | 0.350 → **0.452** (+0.102) | 0.416 → **0.504** (+0.088) |
| Year-end macro-F1 (last 12 wk) | 0.379 → **0.478** (+0.099) | 0.614 → **0.651** (+0.037) |
| Classes kept usable (F1≥0.5)/wk | 81 → **100** (+19) | 133 → **139** (+6) |
| catalogue-mean F1 (diluted) | 0.467 → 0.537 | 0.686 → 0.712 |

→ 20–29% relative lifts where the loop acts, vs the ~4% the head-dominated catalogue
accuracy showed. The "worst single class" metric was dropped (always ~0 — some class
is always dead).

**Table V — annual labelling cost** (MFWDD-triggered ≡ scheduled at equal cadence, so
collapsed to one "Global retrain (N×/yr)" row): ours 2.5–26k labels vs global retrain
17–99M. Week-1 ours K=50 (26k, acc 0.668) even edges the 2×/yr global retrain (17M,
0.659).

Both render clean (16-pp PDF). Earlier scratch figure `figs/repair/fig_where_it_matters.png`
is NOT used in the paper.

---

#### History (two-regime single table — superseded by the split above)
Two-regime accuracy table; Week-1 numbers from the all-flagged repair run
(`results/repair/joint_repair_allflagged_w1_v01/`, SLURM job 625613, 51 fwd weeks,
160 classes, global F1 0.323→0.455, stable +0.021 → no poaching).

### Two-regime table (what's now in the paper)

**Week-1 source — degraded regime (forward year spans the Week-10 sensor shift):**

| Strategy | Labels/yr | Mean F1 | Mean acc |
|---|---:|---:|---:|
| Do nothing (frozen) | 0 | 0.467 | 0.603 |
| UDA/TTA | 0 | ≤0.467 | ≤0.603 |
| **Ours (lean, K=10)** | **2.9k** | **0.525** | **0.654** |
| **Ours (K=50)** | **26k** | **0.537** | **0.668** |
| MFWDD → retrain (~2×/yr) | 17M | 0.537 | 0.659 |
| Periodic monthly retrain | 99M | 0.755 | 0.834 |
| Ceiling | — | 0.771 | 0.846 |

→ **ours lifts +0.070 F1 / +0.065 acc over doing nothing for 0.31% of a retrain's
labels, and matches the 2×/yr full retrain (17M labels) at ~600× lower cost.**

**Week-16 source — clean regime (post-artifact, healthy peak):**

| Strategy | Labels/yr | Mean F1 | Mean acc |
|---|---:|---:|---:|
| Do nothing (frozen) | 0 | 0.686 | 0.796 |
| UDA/TTA | 0 | ≤0.686 | ≤0.796 |
| **Ours (lean, K=10)** | **2.5k** | **0.710** | **0.809** |
| **Ours (K=50)** | **25k** | **0.712** | **0.811** |
| MFWDD → retrain (~6×/yr) | 50M | 0.785 | 0.856 |
| Periodic monthly retrain | 99M | 0.800 | 0.862 |
| Ceiling | — | 0.829 | 0.883 |

The two regimes bracket the envelope: clean regime → small room to help (+0.015 acc);
degraded regime → frozen collapses and ours recovers a big chunk (+0.065 acc). In both,
ours is the only sub-million-label strategy that *beats* doing nothing.

---

#### (Original single-regime Week-16 details below, for reference)

| Strategy | Labeled flows / yr | Mean F1 | Mean acc | Notes |
|---|---:|---:|---:|---|
| Do nothing (frozen) | 0 | 0.686 | 0.796 | measured on softmax isolation panel |
| UDA / TTA (DANN/TENT/CoTTA) | 0 | ≤ 0.686 | ≤ 0.796 | negative transfer; no labels but no lift |
| **Ours (lean, high-thr, K=10)** | **2,532** | **0.710** | **0.809** | 0.031% of a retrain; half the labels, −0.002 quality |
| **Ours, K=10** | **4,916** | **0.712** | **0.811** | 0.059% of a retrain |
| **Ours, K=50** | **24,579** | **0.712** | **0.811** | 0.297% of a retrain |
| MFWDD → retrain (~6×/yr) | 49,680,000 | 0.785 | 0.856 | idealised; cannot isolate → full retrain per alarm |
| Periodic retrain, monthly (×12) | 99,360,000 | 0.800 | 0.862 | idealised |
| Periodic retrain, quarterly (×4) | 33,120,000 | 0.769 | 0.848 | idealised |
| Retrain ceiling (per-week peak) | — | 0.829 | 0.883 | upper bound reference |

**On the "lower threshold" you asked for — important finding (read this):** a *lower*
threshold is **strictly dominated** in this dataset. The canonical operating point
already repairs every *repairable* degraded class, so dropping the threshold catches
only the unrepairable residue and false alarms — bleed jumps 0.05 → 0.90 → 0.98 while
F1/acc stay flat at 0.712/0.811. The label budget just inflates (24.6k → 192k → 209k
at K=50). So I added the **opposite, useful knob**: a *higher* threshold ("lean",
recall 0.55, false-alarm rate 1.1%) that roughly **halves the labels** (4.9k → 2.5k at
K=10) for −0.002 F1. If you genuinely want the literal low-threshold row shown anyway
(e.g. to make the dominance explicit), it's a one-line change — tell me.

**Full retrain is impractical under ECH (your point #2) — now in the paper, subtly.**
Added footnote $^{e}$ on the 50M/99M retrain rows + a clause in the prose: each retrain
presupposes a freshly *labeled* catalogue, and the Encrypted Client Hello rollout
erodes the server-name (SNI) side-channel those labels are bootstrapped from — so the
millions-of-labels budgets are optimistic lower bounds. Stated as a half-sentence, not
a soapbox.

**Key supporting numbers**
- Full retrain cost = 180 classes × 46,000 flows = **8,280,000** labeled flows.
- Ground truth over the forward year: 1,847 degraded class-weeks, 2,710 healthy,
  136/180 classes degrade at some point (75.6%), 384 episodes/yr.
- Ours operating point: recall **0.782**, natural false-alarm bleed **0.0488**.
  → 300 detected episodes/yr + 191 false alarms/yr drive the K×labels count.
- MFWDD: recall caps at **0.62** (cannot reach our 0.78); cadence is
  threshold-dependent, central **5.8 retrains/yr** (range 2.9–14.4 across n_sigma
  0.5–2.0). Charged the honest floor: one full retrain per alarm because it cannot
  say *which* class broke.

**Things to address / decide**
- [ ] Ours K=10 and K=50 both read 0.712 — the F1 is set by *which* class-weeks get
  repaired (all-flagged), not by K. K only changes the label budget. Confirm you want
  both rows showing the same F1 (it's correct, but a reader may expect K=50 > K=10).
- [ ] The retrain rows are **idealised** (assume recovery to ~peak each retrain, with
  the week-16 decay shape). The note says so in the JSON; confirm the paper caption
  also says "idealised" so MFWDD/periodic aren't read as measured.
- [ ] Label-shift bleed variants exist if you want the conservative column:
  K=10 → 13,511 labels (with label-shift false alarms), K=50 → 67,553. Still <1% of a
  retrain. Currently the table uses the natural-bleed numbers.

---

## 2. DANN: alignment vs. retraining confound — RESOLVED

Source: `results/inference/dann_alignment_confound.json`
Generator: `scripts/analysis/dann_alignment_confound.py`
In paper: replaced the "we cannot separate alignment from retraining" caveat in the
negative-transfer section.

Mean forward accuracy over 44 common weeks (Week-1 source, protocol frac=0.1 seed=42):

| Model | Mean fwd acc | Δ vs frozen |
|---|---:|---:|
| Frozen Week-1 source (vanilla) | 0.6123 | — |
| DANN diagonal, λ_dann > 0 | 0.6767 | **+0.0644** |
| DANN diagonal, λ_dann = 0 (control) | 0.6187 | +0.0065 |

**Decomposition of the +0.064 DANN gain:**
- Alignment-only = λ>0 − λ=0 = **+0.058** (positive in **42/44** weeks)
- Retraining-only = λ=0 − vanilla = **+0.007** (positive in 30/44 weeks)

**Reading:** the DANN forward gain is almost entirely the adversarial alignment
objective, *not* an artifact of retraining a fresh per-week model. This **confirms**
the discrete-drift thesis rather than threatening it: the Week-1 forward window spans
the global Week-10 sensor event, so global alignment has genuinely global structure to
exploit. On the clean Week-16 source (per-class drift only) DANN nets just +0.006.

**Things to address / decide**
- [ ] Coverage: control trained 45/52 weeks; **weeks 36–42 timed out** at the 4h
  limit (excluded from the 44-week comparison too). The conclusion is unaffected
  (42/44 positive), but if you want full 52-week coverage I can requeue those 7 weeks.

---

## 3. Experiments feeding the table

### 3a. QUIC monitor (BBSE residual vs uncorrected vs MFWDD)
Source: `results/quic_monitor/auroc_anomaly_results.json`
Week-44 source, 102 classes.

Under benign viral-spike volatility (the regime where label shift should fool a naive
detector), AUROC:

| Detector | AUROC (viral regime) | FPR @ 95% TPR |
|---|---:|---:|
| **BBSE-corrected residual** | **0.736** | 0.75 |
| BBSE-soft | 0.750 | 0.75 |
| RLLS | 0.774 | 0.83 |
| EM | 0.792 | 0.75 |
| Uncorrected entropy | 0.566 | 0.92 |
| MFWDD-style global | 0.458 | 0.75 |

Clean regime: all detectors AUROC 1.0. Thesis pattern holds on QUIC — correction beats
uncorrected (0.736 vs 0.566) and global drift detection (0.458).

**Address / decide**
- [ ] **Small sample: only 3 real eval weeks** (45/46/47; 2 anomalous, 1 clean). The
  AUROC is computed over injected viral windows (36 viral / 18 clean), so it's not
  literally n=3, but the underlying real-week base is thin. Flag this as a limitation
  or treat QUIC as a secondary corroboration only.
- [ ] BBSE is not the single best on QUIC (EM/RLLS edge it out here). On TLS BBSE is
  the headline; decide whether to report BBSE for consistency or the best-per-dataset.

### 3b. All-flagged TLS few-shot repair (no cumulative poaching)
Source: `results/repair/joint_repair_allflagged_v01/metrics.json`
Week-16 source, 36 forward weeks, K=50, NCM + k-NN, seeds {1,2,3,4,42}.

Global macro-F1 over 180 classes, averaged across the forward year:

| | Before | After (NCM joint) | Δ |
|---|---:|---:|---:|
| Global (180 classes) | 0.5603 | 0.6008 | **+0.0405** |
| Stable (43 never-flagged) | 0.5740 | 0.5852 | **+0.0112** |

**Reading:** repairing every monitor-flagged class jointly *raises* the stable classes
too (+0.011), so there is **no cumulative poaching** — fixing teleporters doesn't cost
the classes that were fine. ~55 classes flagged/week, ~48 repairable, ~3.7 false
alarms/week. This is the result that lifts the table's ours-F1 to 0.712.

**Address / decide**
- [ ] 6.3 flagged-but-unrepairable classes/week (too few support samples). Worth a
  sentence on what happens to them (left frozen — they're the residual gap to the
  0.829 ceiling).

---

## Summary of open decisions
1. ~~Add accuracy column~~ — DONE (Mean acc column, frozen 0.796 → ours 0.811).
2. ~~Add a lower-threshold variant~~ — DONE, but as a *higher*-threshold "lean" row;
   the literal lower threshold is dominated (see §1). Confirm the lean direction, or
   tell me to show the literal low-threshold row instead.
3. ~~Make full-retrain impracticality clear (ECH)~~ — DONE (footnote $^{e}$ + prose clause).
4. **BBSE-vs-best-estimator framing on QUIC** — this is the choice of: report BBSE on
   QUIC for consistency with the TLS headline (recommended; add a line noting the whole
   corrector family clears ~0.74–0.79 while uncorrected/global sit at 0.46–0.57), vs
   report best-per-dataset (EM, 0.792) which is higher but switches the headline
   estimator. **My recommendation: BBSE for consistency.** Your call.
5. QUIC small-sample caveat — only 3 real eval weeks; where/whether to state it.
6. Requeue DANN λ=0 weeks 36–42 for full 52-week coverage? (optional, conclusion holds).
7. One line on the ~6/week unrepairable flagged classes (residual gap to the 0.829 ceiling).

Status: the labeling-cost table (accuracy + lean row + ECH note) is edited into
`paper/main.tex`; PDF recompiles clean (16 pp). Committed locally; **not pushed** —
holding for your confirmation on the lean-direction decision (#2) and the QUIC
framing (#4).
