# Mechanism v2: closing the oracle gap in drift maintenance

*Working doc, updated 2026-07-02. Continues `REPAIR_BAKEOFF_RESULTS.md`. All results
joint-validated (global + stable macro-F1 over 180 classes); Week-16 regime unless
marked; Week-1 confirmations noted. Full-year runs on **held-out** eval against the
**deployed frozen-softmax head** (the honest "do nothing" baseline).*

---

## TL;DR

**Problem.** Even with monitor + few-shot repair, catalogue macro-F1 decays all year —
yet the frozen embedder separates every broken class from its confuser at AUC 0.996,
and simulation shows oracle-quality repair+detection would make the decay *vanish*.
The decline is an engineering gap, not a property of the drift.

**Root causes (diagnosed).** Detection: the deepest collapses made the monitor's score
*undefined* (region-death), and confidently-wrong breaks are invisible to any entropy
statistic. Repair: the per-class patch-NCM architecture wastes a near-oracle boundary
— it saturates at +0.026 due to coverage and promotion-shortfall leaks.

**Final mechanism (validated).** Detector v2 (entropy residual OR region-death,
latched; recall 0.71→0.83) → K=10 current-week labels per flagged class-week → a
**weekly-refit multinomial linear head** on the frozen embedder, trained only on
labels a deployed system actually has (full source week + all previously-paid shots).
No routing (neutral), no source-eviction (loses), LR not SVM. Warm-started fit:
seconds–minutes/week.

**FINAL RESULTS (full-year, held-out eval, vs deployed softmax = do nothing):**

| regime | full stack (K=10) | oracle-bank ceiling | % captured | today's repair |
|---|---|---|---|---|
| Week-16 (clean) | **+0.075** | +0.104 | 72% | +0.026 |
| Week-1 (degraded) | **+0.191** | +0.245 | 78% | +0.070 |

Label budget (critic-corrected): **≈16.5–20k labels/yr at K=10** (K per flagged
class-*week*, latched flags — NOT per episode) ≈ 0.2% of one retrain — similar budget
to today's K=50 row for ~3× the lift. Stable classes rise everywhere (W1 stable
+0.158); the Week-1 curve has *positive slope* (the paid bank compounds) while the
deployed model sinks 0.45→0.37. K is a budget knob: W16 K10≈K50; W1 K50 adds ~+0.02.
Seed noise ±0.002 (≪ effects).

---

## 1. The problem: the decay is an engineering gap

![oracle repair simulation](figs/repair/fig_oracle_repair_sim.png)

| strategy (simulated on the real panel) | year-mean | year-end | slope /wk |
|---|---|---|---|
| Frozen (do nothing) | 0.686 | 0.614 | −0.0065 |
| Today's repair (monitor + NCM few-shot) | 0.712 | 0.651 | −0.0053 |
| Oracle repair, our detection | 0.771 | 0.743 | −0.0025 |
| **Oracle repair + oracle detection** | **0.809** | **0.804** | **−0.0005 ≈ flat** |

Year-end deficit decomposition: **repair quality +0.092** > **detection +0.061** ≫
irreducible benign decay ≈0.02/yr. Two supporting facts:

- **The embedder is innocent:** every worst teleported class vs its confuser is
  ~perfectly *linearly* separable in the frozen 600-d space (oracle AUC 0.996, 8/8
  pairs; RBF adds nothing). It's a *decision/label* problem.
- **The degraded set grows** (22 → 75 classes/week across the year) *and* each NCM
  "fix" only restores to ~0.47 vs healthy ~0.84 — a growing pile of half-fixed classes.

## 2. Root causes

![gap anatomy](figs/repair/fig_oracle_gap_anatomy.png)

### 2a. Detection: why 29% of degradations were missed
The 535 missed degraded class-weeks split into three failure modes (panel a):

| mode | share | nature | fix |
|---|---|---|---|
| **Region-death** | 32% | score is **NaN** when the class's predicted region collapses (<20 samples) — total breaks invisible *by construction* | **dead-region rule**: flag when a healthy reference region disappears (+0 bleed; a "vanished-or-collapsed" alarm is even label-free to verify) |
| **Confidently-wrong** | 33% | flows absorbed by a confuser *with low entropy* — invisible to any entropy statistic | softmax-**shape** signals see them (KL 0.905, head-disagreement 0.80) **but** BBSE-correcting them destroys exactly that sensitivity (a CW break *is* a composition change). Deployable: margin **gated by volume-swap** |
| Deep low-score | 36% | far under threshold; threshold moves cost bleed exponentially | partially recovered by the latch |

**Detector v2 =** `R_corr > thr` **OR** region-death, latched until release:
recall **0.710 → 0.826** (bleed 4.9→8.3; bleed-neutral variant 0.788 @ 4.6%).
**+ swap-gated shape rule → 0.871** (validated; label-shift false-alarm rate *better*
than the base detector's own). Honest residual: ~160 small-drop cells with no
volume/shape footprint.

### 2b. Repair: the architecture wasted a near-oracle boundary
Loss accounting of the best per-class ("gate") architecture (panel b, week 40):

- Few-shot boundary quality: **0.986** recall vs oracle 0.998 → not the bottleneck.
- **L1 coverage ≈ 0.065:** the ≥K+20-current-samples rule excluded *most* flagged
  classes (week 50: 50 too-small vs 12 repaired).
- **L3 promotion shortfall ≈ 0.049:** recall the boundary could reclaim but a safe
  threshold can't take (aggressive promotion poaches — assignment needs *one-vs-all*
  separation, the gate only exploits *pairwise*).
- Gate false-demotions: minor (+0.005). Gate family ceiling: **+0.026**.

Data-side rules established en route: shots must be **current-week** (stale shots
can't match a drifted class); negatives must be **clean + historical** (the confuser
is stable, so its old labels are clean; PU/unlabeled negatives poison the boundary);
each alone fails, together they win.

## 3. The mechanism

![mechanism schematic](figs/repair/fig_mechanism_schematic.png)

One decision replaces all per-class patches: a **multinomial LR head** (linear probe
on the frozen embedder — no embedder retraining) refit weekly on the **paid bank**:
the full labeled source week + every K-shot batch already purchased at previously
flagged class-weeks. Adaptive-K (`min(K, n−10)`, ≥15 samples) removes the coverage
gate. **Routing (v3):** deployed softmax serves the healthy bulk; the head serves any
sample whose (softmax- or head-) predicted class is currently flagged — so early
weeks keep the deployed model's peak, late weeks get the head's adaptation.

Honesty rules baked into every run: labels = deployment-real only (`--bank paid`;
the true-labels bank is computed *only* as a ceiling); current-week shots held out of
eval; comparator = deployed softmax head. Cost: same K-labels-per-flagged-class
budget as the paper's current method; the head fit is a warm-started linear solve
(seconds–minutes per week).

## 4. Results (final, full-year, held-out eval; all arrays complete)

![grand comparison](figs/repair/fig_grand_comparison.png)

**Full-year leaderboard vs the deployed frozen softmax** (log-verified; K=10 unless noted):

| regime | config | vs deployed | Δ stable (vs NCM base) |
|---|---|---|---|
| Week-16 | **FULL STACK: detv2 + paid head** | **+0.0747** | +0.1006 |
| Week-16 | detv2 + paid + route | +0.0736 | +0.0860 |
| Week-16 | detv2 + paid_evict | +0.0708 | +0.0971 |
| Week-16 | v2 head, old detector | +0.0633 | +0.0858 |
| Week-16 | K=50 (old det.) | +0.0628 | +0.0787 |
| Week-16 | oracle-bank ceiling (K=50) | +0.1040 | +0.1427 |
| Week-16 | detv2 + evict + union routing | +0.0229 | +0.0735 |
| Week-1 | **FULL STACK: detv2 + paid head** | **+0.1914** | +0.1580 |
| Week-1 | detv2 + route | +0.1907 | +0.1474 |
| Week-1 | K=50 routed (old det.) | +0.1977 | +0.0203 |
| Week-1 | v3 routed (old det.) | +0.1787 | +0.0305 |
| Week-1 | oracle-bank ceiling (K=50) | +0.2453 | +0.2541 |

Signatures: Week-16 crossover at ~week 24 then a widening +0.06–0.10 gap (deployed
sinks to 0.57); **Week-1 head *rises* over the year** while deployed sinks 0.45→0.37 —
year-end gap ≈ +0.28. Detector v2 adds +0.011 (W16) / +0.013 (W1) over the old
monitor. K is a budget knob: W16 K10≈K50; W1 K50 adds ~+0.02 (heavier drift → more
shots keep paying). Routing is ~neutral on year-means (protects only the short
pre-crossover window); union routing and source-eviction lose on full-year — both
closed in the ledger.

### 4b. QUIC check — confirms the crossover, cannot test the long-horizon claim
On CESNET-QUIC22 (source wk44, eval wks 45–47 only) the head **loses** to deployed
(−0.047/−0.014/−0.016) — exactly as TLS behaves 1–3 weeks post-source (TLS crossover
≈ week 8; before it the deep deployed head beats a linear probe with an empty bank;
both ≫ NCM). QUIC has no long-horizon data, so it **cannot corroborate** the
mechanism's drift-accumulation benefit — and we say so rather than spin it.
**Paper consequence:** the claim is horizon-qualified — *the head pays after ~2 months
of accumulated drift; before that, routing holds you at deployed level.*
(`results/quic_head/quic_head_corroboration.json`.)

### 4c. Critic corrections (interim; dynamic checks running)
- **Label budget corrected:** the head pays K per flagged class-*week* (latched flags),
  not per episode → **≈16.5k (base) / 19.8k (detv2) labels/yr at K=10 on Week-16** —
  NOT ~5k. Honest headline: **~3× the lift of today's repair at a similar (~25k-row)
  budget**, ≈0.2% of one retrain.
- Paid-bank draw shares rows with the actually-labeled current shots only up to RNG —
  bookkeeping fix scheduled for the flags-v3 rerun (performance impact ≈ nil).
- Clean bills: Ntrue-gate leakage immaterial (98% of flags reproduced label-free);
  subsample-vs-panel comparator gap ~0.004; "stable set" is retrospective (phrase as
  diagnostic); deployed's stable classes decay too, so the head's stable gains are real.
- Seed spread (first waves): ±0.002 — far below the +0.075/+0.179 effects.

## 5. Checked and closed (the negative-results ledger)

| idea | verdict |
|---|---|
| SimpleShot / multi-proto / cosine / Mahalanobis / transductive-NCM | per-class recall mirages — **poaching**; joint-validated ≈ NCM. Rule: *never trust per-class recall without joint validation* |
| Kernels (RBF) | nothing to gain — geometry is linear (0.996 vs 0.997) |
| SVM as per-class boundary | Platt cost prohibitive; LR ≈ linear-SVM |
| SVM as the head | **fair rematch complete (user-pushed):** the initial "2× worse" was an unfair default-C test — tuned scaled OvR-SVM (C=0.01) reaches within **−0.007** of LR on hard weeks (+0.154 vs +0.161) but at ~5× fit cost; Crammer-Singer +0.135 at 20×; hinge/SGD trail. Scaled-LR control ≈ LR (scaling irrelevant). **LR stays: equal-or-better at lowest cost** (results/repair/svm_head_rematch/) |
| Recall promotion (any threshold, any negatives) | poaches; gets *worse* with more labels |
| Per-class calibrated gate thresholds / surgical confuser-scope gate | move along the same global↔stable frontier, don't break it |
| Threshold tuning of the base detector | dead — the recall/bleed knee is at the current operating point |
| BBSE-correcting shape signals | restores label-shift immunity but **destroys CW sensitivity** — the tension is structural |
| **Union routing** (deployed owns old mode, head adds new-mode claims) | full-year W16 **+0.023** ≪ unrouted +0.075 — the head beats deployed even on old modes; elegant idea, empirically dominated |
| **Source-eviction** (`paid_evict`: cap stale source rows for drifted classes) | quick-week win (+0.006) did NOT generalize — full-year W16 +0.0708 < paid +0.0747; capped old-mode mass still helps bimodal drift |
| Routing (replace-mode) | ~neutral on year-means; only protects the ~8-week pre-crossover window |
| Higher K on clean regime | W16 K10 ≈ K50 — extra shots only pay under heavy drift (W1 +0.02) |

## 5b. ROUND 2 — the remaining oracle gap, decomposed and attacked (complete)

**Decomposition (sum-checked):** of the paid→oracle-bank gap, **75% is fresh-label
DENSITY** (~150 recent labels on *both sides* of a drifted boundary; K50-on-flagged-only
does nothing, coverage nil, eviction nil, **recency negative** — accumulated old shots
are an asset); ~25% is **detection residual**, where **over-flagging is nearly free**
(false alarms cost labels, not quality). Beyond the oracle bank: a linear-head
shortfall on degraded classes (+0.048/+0.061) that richer heads do NOT fix — the first
genuinely embedder-level component.

**Detector ladder (full-year W16, vs deployed softmax):** v2 +0.0747 → v3 +0.0787 →
v4 +0.0784 (adj_tv: shift-invariant by construction, +0.012 recall, but targets cells
the head can't exploit) → **v5 (recall-tuned, thr 0.10) +0.0857 — ships.** The
detection lever is the threshold, not new signals.

**Swing verdicts:**
- *Head capacity:* **linear is enough** — MLP −0.010, RFF −0.065, calibration −0.004
  vs linear on the oracle bank. Matches the 0.996-linear separability.
- *Detection residual:* adj_tv is the only shift-robust new signal (CUSUM dies on
  persistent benign drift; z-ensembles threshold-dishonest; donor-anomaly empty);
  the residual ~216 cells are dominated by 3 chronic classes.
- *Bank label-efficiency:* **all label-free tricks fail** — pseudo-expansion ≤+0.004
  (confident pseudo-labels carry no boundary information), active selection nil,
  recency decay risky (0.90 collapses stable classes). **The density gap needs real
  labels** — the operational recommendation is: when a class is flagged, label
  ~100–150 current samples of it *and its top confusers*, not K=10 of the class alone.

## 6. Open items
1. Critic dynamic checks (seed-variance ≈ done at ±0.002; **lag-1 warm-start causality** running) — gates the paper edits.
2. Flags v3 (swap-gated detector 0.826→0.871): agent in the bit-exact reproduction gate; then full-stack rerun (+ the paid-draw bookkeeping fix).
3. Fair-SVM rematch: formality (interim: scaled SVM still −0.02 behind LR at 3–6× fit cost; Crammer-Singer + hard-weeks running).
4. Paper integration: operational section + labeling-cost table (corrected ~16.5–20k budget, detector-v2 bleed), horizon-qualified claim, retrospective-stable phrasing.
5. **Retrain-idealisation fix (user-caught) — kills a paper claim.** Week-1 idealised
   retrains previously re-experienced the week-10 cliff as an *aging* effect (it's a
   *calendar* event); post-cliff cohorts must age along the clean profile. Corrected
   cells: 2×/yr F1 0.537→**0.634**, acc 0.659→**0.750**; monthly 0.755→**0.811**,
   0.834→**0.869**. Consequence: the paper's "ours matches a 2×/yr retrain" line was
   artifact-propped and MUST be removed — honest form: the 2×/yr retrain buys +0.10 F1
   over the old repair at 640× the labels. Grand figure fixed; `tab:labelcost` W1
   cells + caption to update at paper integration.

## Reproducibility
`scripts/analysis/joint_repair_discriminative.py` (`--decision multinomial --bank paid
--fast --route --flags ...`); `scripts/analysis/build_flags_v2.py`; diagnostics:
`results/detection_gap/`, `results/repair_gap/loss_accounting.json`,
`results/oracle_sim/oracle_sim.json`; sweeps: `slurm_files/run_disc_*.slurm`;
prior arc: `REPAIR_BAKEOFF_RESULTS.md`.
