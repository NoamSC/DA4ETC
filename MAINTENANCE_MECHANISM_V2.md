# Closing the oracle gap: why maintenance degrades, what we found, and mechanism v2

Working doc, 2026-07-02. Continues `REPAIR_BAKEOFF_RESULTS.md` (§6–9). All numbers
joint-validated on the Week-16 regime unless marked; Week-1 confirmations noted.

---

## 1. The problem

Even **with** our monitor + few-shot repair, catalogue macro-F1 declines over the
forward year (0.71 → 0.65). Two facts made this puzzling:

1. **The frozen embedder is not the limit.** Every worst teleported class is
   ~perfectly **linearly separable** from its confuser in the frozen 600-d embedding
   (oracle 2-class AUC **0.996**, 8/8 pairs) — yet the deployed repair realizes only a
   fraction of that.
2. **The decline is not benign drift.** Simulating oracle-quality repair on the real
   panel shows the decay almost vanishes:

![oracle repair simulation](figs/repair/fig_oracle_repair_sim.png)

| curve | year-mean | year-end | slope /wk |
|---|---|---|---|
| Frozen (do nothing) | 0.686 | 0.614 | −0.0065 |
| Measured repair (ours) | 0.712 | 0.651 | −0.0053 |
| Oracle repair, detected-only | 0.771 | 0.743 | −0.0025 |
| **Oracle repair + perfect detection** | **0.809** | **0.804** | **−0.0005 ≈ flat** |

**Decomposition of the year-end deficit:** partial repair quality **+0.092**,
detection misses **+0.061**, irreducible benign decay **≈0.02/year**. The observed
degradation is an *engineering gap*, not a property of the drift. So: why exactly are
detection and repair below oracle, and how do we close each?

---

## 2. Findings

![gap anatomy](figs/repair/fig_oracle_gap_anatomy.png)

### 2a. Detection — the deepest breaks were structurally invisible
Anatomy of the 535 missed degraded class-weeks (panel a):

- **Region-death, 32%.** The monitor's score is **NaN exactly when collapse is
  total**: R_corr is computed over the class's predicted region, and when the class
  breaks completely that region has <20 samples — no score, no flag. The *hardest*
  degradations (median drop 0.63) were invisible by construction, not under-scored.
- **Confidently-wrong, 33%.** The class's flows are absorbed by a confuser **with low
  entropy** — the model is confident and wrong. Invisible to *any* entropy statistic
  (a supervised probe shows these cells are separable, so signal exists elsewhere —
  under investigation: volume-swap, region-drift, head-disagreement signals).
- **Deep low-score, 36%.** Mostly far below threshold (median margin 0.20) — not
  fixable by threshold tuning: the recall-bleed knee sits at the current operating
  point (recall 0.78 ⇒ 22% bleed).

**Fix (validated on the panel, both regimes):** flag if `R_corr > thr` **or** the
class's predicted region died (had a healthy reference region, now <20 samples);
**latch** the flag until `R_corr < 0.15`. Recall **0.710 → 0.826** at bleed
4.9→8.3% (or a bleed-neutral variant: **0.788 @ 4.6%** — a free upgrade). Closes
~half the detection gap (≈ +0.02 year-mean F1). Note: a region-death alarm is
verification-free when the class genuinely vanished (no flows to label), so its
false-alarm label cost is ~0.

### 2b. Repair — the boundary was never the problem; the architecture was
Loss accounting of the best gate-architecture pipeline (panel b, week 40):

- The few-shot boundary is **already near-oracle** (0.986 recall on held-out current
  samples at K=50 vs oracle 0.998). Margin tuning, kernels, better negatives — all
  second-order. The gate+promote architecture **saturates at ~+0.026** global.
- **L1 — coverage (the biggest leak, ~0.065):** the "needs ≥K+20 current samples"
  rule excluded *most* flagged classes (week 50: 50 too-small vs 12 repaired).
- **L3 — promotion shortfall (~0.049):** recall the boundary could reclaim but a
  conservative threshold doesn't. Aggressive promotion in the gate architecture
  poaches (assignment needs one-vs-all separation, not the pairwise kind the gate
  exploits); gate false-demotions are minor (+0.005).
- Data matters too (established en route): **current-week positives** (labeled this
  week, held out of eval) + **clean historical negatives** (all weeks < eval; the
  confuser is stable, so its old labels are clean) beat stale shots + PU negatives —
  each alone fails, together +0.0034. And per-class **recall metrics without joint
  validation over-credit poaching** (SimpleShot's +0.18 recall = −0.003 joint).

### 2c. The synthesis insight
Both leaks point at one design error: **patching a nearest-prototype decision with
per-class corrections**. The fix is to *replace the decision*: one **multinomial
linear head** on the frozen embedder, refit weekly from labels a deployed system
already has. Assignment becomes native (kills L3); any class with any shots
participates (kills L1); stable classes get re-anchored too.

---

## 3. Mechanism v2 (built; full-year validation in flight)

**Detector:** `R_corr > thr` **or** region-death, with latch (release 0.15).
**Decision:** multinomial LR head (frozen embedder, linear — retraining-free) refit
weekly on the **paid bank**:
- full labeled source week (exists by construction),
- the K shots **already paid for** at every previously-flagged class-week
  (accumulated repair budget — zero *additional* labels vs today's method),
- adaptive-K current-week shots for flagged classes (≥15 samples → `min(K, n−10)`;
  small classes get fewer shots instead of exclusion).

**Evaluation honesty:** current-week shots are held out of eval (no leakage); the
comparator includes the **deployed frozen-softmax head** (the NCM base used by the
repair literature is weaker and flatters any method); an **oracle bank** variant
(true labels of prior weeks — not deployment-real) is run only as the ceiling.

**Status of numbers:**

| decision (same K=50 label budget) | Δ global vs NCM-joint | Δ stable |
|---|---|---|
| NCM prototype swap (baseline) | +0.0405* | +0.0112 |
| best gate architecture (saturated) | +0.0257 (held-out eval) | +0.0049 |
| **multinomial head, paid bank** (2-week smoke) | **+0.094** | **+0.098** |
| multinomial head, oracle bank (2-week smoke, ceiling) | +0.111 | +0.129 |

*NCM's +0.0405 is on the full-repair eval; held-out eval numbers are lower for all
methods — the full-year run reports both consistently.
The striking part: the paid bank keeps ~85% of the oracle-bank gain, and **stable
classes improve as much as flagged ones** (the head re-anchors everything to the
recent distribution). Full-year, both regimes, vs the deployed-softmax baseline:
running (`slurm 635747`).

---

### 2d. Confidently-wrong degradations ARE detectable label-free — with a deep catch
On the 175 CW-core cells (entropy AUROC **0.107** — *anti*-informative, confirming the
premise), other label-free signals see them clearly: **KL of the predicted-region
softmax shape vs reference: AUROC 0.905**; head-disagreement (softmax vs NCM) 0.797;
margin-drop 0.784; paired **volume swap** (BBSE loss of c ∧ confuser gain) 0.670 but
uniquely label-shift-robust.

**The catch (thesis-relevant):** the strong shape signals inherit the *naive*
detector's label-shift fragility (margin fires on 17–39% of healthy cells under benign
shift), and **BBSE-correcting them destroys exactly the CW sensitivity** (0.784→0.327)
— because a confidently-wrong break *is* a composition change; the correction that
grants label-shift immunity explains the symptom away. Sensitivity to CW breaks and
immunity to benign shift are in direct tension for shape statistics.

**Deployable compromise (validated):** gate the fragile signal by the robust one —
`D2 OR swap>q95 OR (margin-drop>q70 AND swap>0)` → **recall 0.826 → 0.871 at bleed
+0.002**, recovering 64/175 CW cells (36% of the remaining detection gap, ≈+0.006
year-F1), with label-shift false-alarm rates *better than the main detector's own*.
Full detector stack: 0.710 (entropy residual) → 0.826 (+dead-region+latch) → **0.871**
(+swap-gated shape). Residual honest limit: ~160 cells with small drops and no
volume/shape footprint. Caveat: quantile thresholds need periodic recalibration
(late-year bleed rises if fitted early and never updated).

## 4. Open items
1. **Full-year mechanism-v2 verdict** (both regimes, deployed-softmax comparator) — in flight.
2. Fold the full detector stack (0.871) into the labeling-cost table (bleed → label budget)
   and optionally into the v2 pipeline run.
3. Critic pass + paper integration once 1 lands.

## Reproducibility
`scripts/analysis/joint_repair_discriminative.py` (all knobs incl. `--decision
multinomial --bank paid --fast`); diagnostics in `results/detection_gap/`,
`results/repair_gap/loss_accounting.json`, `results/oracle_sim/oracle_sim.json`;
sweeps in `slurm_files/run_disc_*.slurm`; earlier arc in `REPAIR_BAKEOFF_RESULTS.md`.
