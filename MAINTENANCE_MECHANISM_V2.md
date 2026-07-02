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

**Mechanism (v2/v3).** Detector v2 (entropy residual OR region-death, latched,
recall 0.71→0.83) + a **weekly-refit multinomial linear head** on the frozen embedder,
trained only on labels a deployed system actually has (source week + accumulated paid
K-shots) + selective routing (deployed softmax by default, head where flagged).

**Results so far (full-year, held-out, vs deployed softmax = do nothing):**
Week-16 **+0.063**, Week-1 **+0.179** macro-F1 at K=10 (≈4.9k labels/yr — the cheapest
row of the labeling-cost table). ~2.5× today's method at the same label budget; stable
classes rise everywhere; the Week-1 curve *rises* over the year while the deployed
model sinks. Combined detector-v2 runs in flight.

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

## 4. Results so far

![partial per-week curves](figs/repair/fig_mech_v2_partial.png)

**Landed full-year rows** (held-out eval, K=10 ≈ 4.9k labels/yr):

| regime | config | vs deployed softmax | Δ stable | vs today's method |
|---|---|---|---|---|
| Week-16 (clean) | v2 head, paid | **+0.063** | +0.086 | +0.026 → ~2.4× |
| Week-16 | v3 routed | +0.062 | +0.067 | |
| Week-1 (degraded) | v3 routed | **+0.179** | +0.031 | +0.070 → ~2.6× |

Signatures in the curves: Week-16 crossover at ~week 24 then a widening +0.06–0.10
gap; **Week-1 head *rises* over the year** (the paid bank compounds) while the
deployed model sinks — year-end gap ≈ +0.28. Oracle-bank ceiling is only ~+0.03–0.05
above the paid bank: the honest-labels penalty is small.

**All strategies on one axis** (measured, partial, simulated, idealised retrains):

![all strategies](figs/repair/fig_all_strategies_w16.png)

## 5. Checked and closed (the negative-results ledger)

| idea | verdict |
|---|---|
| SimpleShot / multi-proto / cosine / Mahalanobis / transductive-NCM | per-class recall mirages — **poaching**; joint-validated ≈ NCM. Rule: *never trust per-class recall without joint validation* |
| Kernels (RBF) | nothing to gain — geometry is linear (0.996 vs 0.997) |
| SVM as per-class boundary | Platt cost prohibitive; LR ≈ linear-SVM |
| SVM as the head (untuned) | 2× worse than multinomial LR (+0.046 vs +0.094); *fair* rematch (scaling/C/Crammer-Singer) in flight — interim: still behind at 3–6× fit cost |
| Recall promotion (any threshold, any negatives) | poaches; gets *worse* with more labels |
| Per-class calibrated gate thresholds / surgical confuser-scope gate | move along the same global↔stable frontier, don't break it |
| Threshold tuning of the base detector | dead — the recall/bleed knee is at the current operating point |
| BBSE-correcting shape signals | restores label-shift immunity but **destroys CW sensitivity** — the tension is structural |

## 6. Open items
1. Full-year: v2 K=50 rows, Week-1 unrouted, oracle-bank ceilings — finishing.
2. **Combined detector-v2 + head + routing** runs (`636520`) — the full-stack number.
3. Fair-SVM rematch verdict (in flight).
4. Final all-baselines figure (both regimes, incl. oracle sims + idealised retrains),
   labeling-cost-table integration (detector-v2 bleed → label budget), critic pass,
   paper integration.

## Reproducibility
`scripts/analysis/joint_repair_discriminative.py` (`--decision multinomial --bank paid
--fast --route --flags ...`); `scripts/analysis/build_flags_v2.py`; diagnostics:
`results/detection_gap/`, `results/repair_gap/loss_accounting.json`,
`results/oracle_sim/oracle_sim.json`; sweeps: `slurm_files/run_disc_*.slurm`;
prior arc: `REPAIR_BAKEOFF_RESULTS.md`.
