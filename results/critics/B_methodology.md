# Critic B — Methodology & Statistics Audit

*Scope: protocol and statistical rigor of every quantitative claim in `paper/main.tex`
(v12 skeleton). Evidence recomputed from the repo's own artifacts on 2026-07-03.
All paths absolute under `/home/anatbr/students/noamshakedc/da4etc/`.*

**Verdict in one line:** the core scientific claims (discrete drift, negative transfer,
corrected-residual robustness ordering) are protocol-sound and honestly hedged, but the
*operational* numbers — the monitor operating point, the labeling-cost table, and the
new weekly-head results — are tuned and/or accounted on the same full-year ground truth
they are evaluated on, and a reviewer who pulls those threads will find each one.

---

## Finding 1 — Monitor operating point is calibrated in-sample, with ground-truth labels
**SEVERITY: HIGH (affects tab:labelcost, tab:whereitmatters, the isolation Sec. VI-C numbers)**

The canonical threshold (τ = 0.2160 W16 / 0.3536 W1; recall 0.782, bleed 4.9%) is the
95% quantile of the residual over **ground-truth-healthy cells across the entire
forward evaluation year** (`precision_isolation_ablation.py` lines 293–311; output
`figs/isolation_w16/isolation_metrics_fwd.json: operating_point`). Two problems:
(a) identifying "healthy" cells requires exactly the hidden per-class F1 the method
claims not to need; (b) calibration and evaluation share the same year, so the 4.9%
bleed is in-sample by construction (target FPR was 5%).

**Computed evidence (clean split, this audit).** Calibrating the same 5%-healthy-quantile
recipe on only the first 12 forward weeks and evaluating on weeks 29–52:

| calibration | thr | late-year recall | late-year bleed |
|---|---|---|---|
| published (full-year, label-aware) | 0.216 | 0.718 | **0.067** |
| early-12wk, label-aware | 0.168 | 0.749 | **0.140** |
| early-12wk, fully label-free (all present cells) | 0.502 | **0.426** | 0.009 |

Recall survives a label-aware early/late split (~0.75); the **bleed does not**
(4.9% → 14%, i.e. false-alarm labels ~3×). A fully label-free calibration collapses
recall (early weeks already contain degraded cells). The detection-round-2 harness
(`results/detection_round2/scripts/rules_harness.py`) already implements the correct
recipe — per-class healthy baselines from a 12-week calibration window restricted to
not-yet-flagged cells, with `add_recall_cal` / `add_recall_ver` reported separately —
but this was used only to screen round-2 candidate rules, never to re-derive the
headline operating point.

**FIX:** re-derive τ with the rules_harness calibration-window recipe and quote the
verify-window (wk 29–52) recall/bleed in the paper; propagate the ~2–3× bleed into the
false-alarm labels of tab:labelcost (see Finding 3 — the budget stays ≪1 retrain, so
honesty costs little). State explicitly that the current 0.78/4.9% point is oracle-calibrated.

---

## Finding 2 — Final head numbers (+0.086 / +0.208) are the max of a ~60-config search on the same full-year stream; detector v5 threshold is recall-tuned on the eval year
**SEVERITY: HIGH (the paper's newest headline)**

`MAINTENANCE_MECHANISM_V2.md` §5b records the selection openly: detector ladder
v2 +0.0747 → v3 +0.0787 → v4 +0.0784 → **v5 (recall-tuned, thr 0.10) +0.0857 "ships"**,
all scored on the identical full-year Week-16 held-out stream that the paper then
reports; `results/repair/` contains ~60 configuration directories (heads, banks,
routing, eviction, K, C, negatives) evaluated on that same stream, plus 10+ candidate
flag rules × 4 quantiles in `results/detection_round2/rules_eval.json`. There is **no
committed builder script for `flags_v5_*`** (grep finds only consumers), so the shipped
detector is also not reproducible from the repo.

**Mitigating fact worth exploiting (checked via file mtimes):** v5 was frozen on the
W16 stream (flags built Jul 2 20:18, run 20:39) *before* the single Week-1 run
(flags Jul 3 01:14, run 03:41, +0.2078). Week-1 therefore already functions as a
selection-untouched confirmation of the v5 choice — but the paper never says so, and
the W16 +0.086 remains a max-of-many with no correction.

**FIX (cheapest honest guard, mostly free):** (i) state the selection protocol in the
paper: "the detector threshold and head configuration were selected on the Week-16
stream; the Week-1 numbers are a single post-selection run" — this converts +0.208
into the trustworthy headline and +0.086 into a development-set figure; (ii) commit a
`build_flags_v5.py`; (iii) optionally re-derive thr 0.10 on the wk17–28 calibration
window and report wk29–52 — the doc's own claim that "over-flagging only costs labels"
predicts the number will survive, so this check is low-risk.

---

## Finding 3 — Labeling-budget accounting is not label-free and undercounts by ~2–3×; prototype (per-episode) vs head (per-class-week) budgets are not the same unit
**SEVERITY: HIGH (tab:labelcost, "≤0.32% of one retrain", "≈20–30k labels/yr")**

`labeling_cost_per_year.py` charges K labels per **ground-truth detected episode** plus
K per **healthy-cell** false alarm (`detected_episodes = recall × n_episodes;
fa = bleed × healthy_classweeks`). Flags on "gray" cells (0.05 < drop ≤ 0.15) are
charged **nothing** — yet in deployment every flag triggers the same K-label purchase,
and the operator cannot distinguish healthy/gray/degraded without labels.

**Computed evidence** (isolation caches, canonical thresholds): W16 has 527 gray-cell
flags (vs 132 healthy false alarms — 4× more), i.e. ~761 uncharged actions/yr = **+38k
labels/yr at K=50 on top of the reported 25k**; W1: +28k on 26k. The repo's own artifact
already contains the honest number and the paper doesn't use it:
`results/labeling_cost/labeling_cost_per_year.json: ours_K50_upperbound_per_classweek
= 142,952` (W16) / 318,879 (W1) vs the reported per-episode 24,579 / 26,019.

Additionally, the head's budget is **per flagged class-week** (latched) while the
prototype rows are **per episode**; the paper concedes this in one clause but still
calls the budgets "comparable". The shipped v5 flag matrices imply, at K=10, up to
~47.5k (W16) and ~70k (W1) labels/yr if every flagged class-week is paid
(3,289 / 6,896 latched flagged class-weeks × 52/T × 10) — vs the paper's "≈20–30k";
the lower figure partly reflects embedded-subsample row shortage (an artifact), not
the deployment protocol.

**FIX:** recompute all "ours" budgets as K × *flagged class-weeks* (or K × flag onsets
for the prototype variant), charging every flag regardless of hidden status; the W16
K=50 row becomes ~60–65k (~0.8% of a retrain) and the qualitative claim ("thousands vs
millions") survives untouched. Quote the head at the flag-matrix-implied cost. State
that budgets are computable label-free (they then genuinely are).

---

## Finding 4 — tab:statrigor reports only the metric on which BBSE wins; its own FAR@95 has BBSE losing
**SEVERITY: MEDIUM-HIGH (selective reporting a reviewer can find in one artifact)**

`results/stats_rigor/stats_rigor_ref16_fwd.json` (the block-bootstrap experiment behind
tab:statrigor) contains, at the headline F1<0.6 cutoff: BBSE **FAR@95 = 0.869
[0.743, 0.908]** vs uncorrected **0.794 [0.717, 0.870]** — the uncorrected detector is
*better* on the paper's headline metric (FAR@95) in the very experiment introduced for
statistical rigor, and the table omits the FAR column. The AUROC CIs also overlap
(0.690 [0.633, 0.745] vs 0.627 [0.585, 0.669]); the paper says so, but only a paired
test can settle ordering — marginal CIs on correlated resamples overstate overlap.

**FIX:** (i) add the FAR@95 column with an explanation (at TPR≥95% on 540 degraded
windows the threshold is forced into the score tail, where the corrected residual has
heavier healthy-tail mass; the operating regime the paper recommends is nowhere near
TPR 0.95 on this hard stream); (ii) compute the **paired ΔAUROC bootstrap** — same
cluster resamples, statistic = AUROC_bbse − AUROC_unc, report the 95% CI / P(Δ>0). One
~20-line change to `stats_rigor.py::cluster_bootstrap`; no new data needed. If the
paired CI excludes 0 (likely, since the point ordering held in every threshold sweep),
the paper gains a genuinely significant claim; if not, the honest hedge is already worded.

---

## Finding 5 — Single-seed / single-run headline numbers, and an arithmetic mix in the DANN decomposition
**SEVERITY: MEDIUM**

- **tab:auroc (Week-1 viral, the 0.982 / 11.1% headline):** one master seed (42;
  `results/anomaly_mm/auroc_anomaly_results.json: config.seed=42`), 9 healthy weeks ×
  12 *correlated* injections = 108 negatives; FAR@95 granularity is 1/108 and 11.1% is
  exactly one healthy week's 12 windows. The paper flags the coarseness but not the
  single seed — the Week-16 replication used 5 seeds, so the asymmetry is visible.
- **DANN diagonal and the λ=0 control are single-seed**, and the control is missing
  weeks 36–42 (`results/inference/dann_alignment_confound.json`: 44 common weeks;
  total gain there = **0.064**, not the 0.067 quoted from the 51-week set). The paper's
  0.067 = 0.007 + 0.058 doesn't add up (0.065); on the common-week set it does
  (0.064 = 0.006 + 0.058).
- The in-file FLAG about the abstract (FAR@90 = 2.8%, "22×", CNN stream) vs body
  (FAR@95, multimodal, no matching row) is correct and must be resolved — the source
  JSON gives MFWDD 59.3% at FAR@90, i.e. 21×, not 61.1%/22×.

**FIX:** rerun the Week-1 viral experiment with the same 5-seed protocol as Week-16
(script already parameterized; hours on cpu-killable); quote the DANN decomposition
entirely on the 44 common weeks and disclose the 7 timed-out control weeks; fix the
abstract numbers per the in-file flag.

---

## Finding 6 — Eval-space mixing in the maintenance/cost story
**SEVERITY: MEDIUM (three distinct spaces cross-compared)**

The paper's Sec. VII quantities live in three spaces: (i) **panel space** — per-class
F1 from full 10%-sample softmax streams (tab:whereitmatters, tab:labelcost "ours"/frozen
rows); (ii) **embedded-subsample space** — macro-F1 on stored-embedding subsets, minus
held-out shots (the head's +0.086/+0.208, 2 seeds — `joint_repair_discriminative.py`
line 244 `head_seeds = seeds[:2]`); (iii) **idealized simulation** — the retrain rows of
tab:labelcost (cohorts recover to ~peak and age along the clean decay curve; footnote e
admits this). Specific violations:
- "roughly 3× the value of the prototype repair at a comparable budget" compares the
  head's +0.086 (space ii) to the prototype's +0.026 (space i). The internal audit
  measured the comparator gap at ~0.004 (`MAINTENANCE_MECHANISM_V2.md` §4c) — fine,
  but that check lives only in an untracked doc; the paper must carry it.
- tab:labelcost's Mean-acc column mixes measured panel accuracy (frozen 0.603 W1 /
  0.796 W16) with the UDA benchmark's different protocol (tab:nt_merged frozen = 0.608 /
  0.798 — the *same quantity* appears with two values two tables apart), and with the
  idealized retrain rows (0.750–0.869) in the same column.

**FIX:** one sentence per table naming the space; reconcile or footnote the
0.603-vs-0.608 / 0.796-vs-0.798 duplicates (different week sets and averaging — say
which); mark retrain rows "simulated" in the table body, not only the footnote.

---

## Finding 7 — "Ours" in tab:whereitmatters/tab:labelcost uses ground truth twice: substitution gated on hidden degraded status, and a per-cell max() clip
**SEVERITY: MEDIUM**

`where_it_matters.py` line 78: post-repair F1 is substituted only where
`present AND deg AND R_corr > thr` — the **ground-truth `deg`** gate uses the hidden
labels the deployed loop lacks, so repairs triggered by false/gray alarms are assumed
perfectly harmless rather than measured; and line 79 `Fo = max(Fo, rep)` means a
repaired cell can never score below the frozen model — per-cell best-of-both is not a
deployable policy (choosing which head to serve per cell requires labels). The same
gate + clip pattern appears in `labeling_cost_per_year.py` (F_lean block). The
all-flagged joint run (`joint_repair_allflagged_v01`) shows repairing false alarms is
roughly harmless on stable classes (+0.011/+0.021), which is the right defense — but
the panel substitution never actually charges the quality consequence of the
gray/false-alarm repairs it doesn't model.

**FIX:** substitute on **every flagged cell** (the all-flagged metrics.json already
contains per-week post-repair F1 including `is_false_alarm` rows) and drop the max()
clip; report the delta vs the current table. Expected movement is small (the doc's own
diagnostics say so) — measuring it converts an oracle-gated simulation into the honest
deployed policy.

---

## Finding 8 — Ground-truth definition constants carry no sensitivity analysis
**SEVERITY: LOW-MEDIUM**

DELTA_DEG = 0.15, EPS_HEALTHY = 0.05, N_MIN = 30 define degraded/healthy/present for
the isolation recall/bleed, the episode counts, the whereitmatters rows, and the entire
cost table. The threshold-sensitivity sweep in the paper (tab:statrigor, cutoffs
{0.55, 0.60, 0.65}) covers only the *week-level* anomaly task, not these cell-level
constants. Since recall (0.78), episodes (266/384-per-yr), and budgets all shift with
DELTA_DEG, a reviewer can ask whether 0.15 was favorable.

**FIX:** one cheap table (reuse the isolation cache, minutes): recall/bleed/episodes/
budget at DELTA_DEG ∈ {0.10, 0.15, 0.20}. The gray-band definition (Finding 3) should
be resolved at the same time — with per-flag charging, EPS_HEALTHY stops mattering for
cost and only DELTA_DEG needs the sweep.

---

## What already survives scrutiny (for balance)
- The negative-transfer table: shared backbone/sample/seed, 5-seed std ≤1e-3 on the
  gradient methods, forward-only correction (v12) — clean.
- The Week-16 viral replication (5 seeds) and the block bootstrap's *design*
  (week-cluster resampling, seeds nested, threshold sweep) are the right instruments.
- The Week-1-as-confirmation structure for v5 (Finding 2) already exists de facto —
  the paper just needs to claim it.
- The honesty hedges already in the text (9-healthy-week coarseness, overlapping CIs,
  QUIC horizon qualification, idealized retrain rows) are real and should be kept.

## Ranked fix list (cost-ordered)
1. State selection protocol + W16-dev/W1-confirm framing; commit flags_v5 builder (hours, no compute).
2. Recompute budgets per flagged class-week from existing artifacts (`ours_K50_upperbound_per_classweek` already in JSON) (hours).
3. Add FAR@95 + paired ΔAUROC bootstrap to stats_rigor (half day).
4. Early-window label-free recalibration of τ + late-year numbers (day, reuses rules_harness).
5. All-flagged substitution without deg-gate/max-clip in whereitmatters (day).
6. 5-seed Week-1 viral rerun; DANN decomposition on common weeks; abstract FAR fix (1–2 days SLURM).
7. DELTA_DEG sensitivity table (hours).
