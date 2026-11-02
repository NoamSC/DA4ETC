# Research Critic A — Thesis & Causal Claims (paper/main.tex, v12)

Reviewer lens: does the evidence establish the causal chain *discrete per-class drift →
global UDA/TTA fails → BBSE per-class monitor + targeted repair is the right paradigm*?

All numbers below were computed fresh from the repo's own artifacts (scripts in
`/home/anatbr/students/noamshakedc/env/claude/config/jobs/5b35bc0b/tmp/`, outputs in
`results/critics/`). Panel = `figs/isolation_w16/isolation_scores_cache.npz`
(F1_true[52wk,180cls], Ntrue, f1_ref, train_pct), Week-16 source, forward weeks 17–52,
class-weeks with N≥30.

---

## Finding 1 — "Abrupt per-class jumps" is a ~75% pattern, not a universal one. **MAJOR**

**Claim attacked:** abstract/intro/conclusion assert the year-long decay "*is* the
accumulation of abrupt, per-class jumps" and that each application "shifts ... in a
single step".

**Evidence computed (step-vs-ramp model comparison, 133 degraded classes with
drop > 0.15):**
- BIC prefers a **single-step** fit over a global linear ramp for **102/133 = 77%** of
  degraded classes (80% of total drop-mass).
- A 4-parameter sigmoid fit gives a 10–90% transition width of **median 1.9 weeks**;
  **53% ≤ 2 weeks** (clean steps), but **27% (36 classes, 25% of drop-mass) have a
  ≥ 8-week transition** — genuinely gradual per-class drift, which the thesis says does
  not exist.
- **32/133 (24%) of "degraded" classes are transient dips**, healthy in > 60% of weeks
  after their first breach — dips, not teleportations.
- The step-week histogram is broadly spread (asynchrony confirmed) **except a 13-class
  cluster at week 50** — the Christmas lull the paper itself classifies as a benign
  holiday artifact, yet these classes sit inside the degraded-class counts.

Fits: `results/critics/step_vs_ramp_fits.json`.

**Verdict:** the *dominant-mode* claim is well supported (and the asynchrony is real);
the *universal* claim is not. Gradual per-class drift is present in ~1/4 of degraded
classes, and gradual per-class drift would ALSO defeat global UDA and ALSO be caught by
a per-class monitor — so the paper loses nothing by admitting it.

**FIX (text + one figure):** report the step/ramp/transient decomposition explicitly
("77% of degraded classes are step-like by BIC, carrying 80% of the lost F1; the
remainder drift gradually or dip transiently") and change "is the accumulation of
abrupt jumps" → "is predominantly the accumulation of abrupt jumps". Exclude or
separately flag the week-50 cluster (see Finding 6). The analysis script is ready to
regenerate this as a CDF-of-transition-width figure.

---

## Finding 2 — The headline monitor numbers are earned on the sensor artifact, not on teleportations. **MAJOR**

**Claim attacked:** abstract "cutting the false-alarm rate to 2.8% at 90% detection —
a 22× reduction"; conclusion "from 23.1% to 11.1% at 95% detection".

**Evidence:** those numbers come from `results/anomaly_mm/auroc_anomaly_results.json`
(Week-1 multimodal stream). In that stream the healthy/degraded split is **exactly the
Week-10 boundary**: healthy = weeks {0,2–9}, degraded = **every** week 10–52 (43/43);
weekly F1 steps 0.721 → 0.568 → 0.446 across weeks 9–11. The binary task's positive
class is therefore defined by the documented ipfixprobe *measurement-infrastructure*
change — the one drift mode the paper itself classifies as "not application drift"
(Modality 1). In the clean teleportation regime the paper's own Week-16 replication
gives BBSE 0.695 vs uncorrected 0.626 (block-bootstrap CIs **overlap**: 0.690
[0.633,0.745] vs 0.627 [0.585,0.669]); only the gap to MFWDD-style (0.586) remains
clearly ordered.

**Verdict:** the paper *does* disclose the Week-16 replication and the CI overlap in
the body (honest), but the abstract and conclusion quote only the sensor-event-stream
numbers. The strong quantitative claim (22×, 2.8%) is thus demonstrated primarily on
Modality 1, while the thesis is about Modality 2. Versus *uncorrected entropy* — the
nearest honest baseline — the clean-regime advantage is +0.07 AUROC with overlapping
CIs, not 22×.

**FIX:** (a) in the abstract, attach the operating regime to the 2.8%/22× claim or
co-quote the Week-16 clean-regime result; (b) in the conclusion, replace "with the
ordering reproduced within the clean Week-16 regime" with the actual Week-16 numbers so
the reader can see the magnitude shrink; (c) optionally run the viral-AUROC experiment
on the Week-1 stream with weeks 10–15 excluded from positives (post-transient) to show
how much of 0.982 survives without the sensor step itself.

---

## Finding 3 — The DANN-diagonal "globalness" interpretation: verified for Week-10 (new supporting analysis the paper should add), but circular for QUIC. **MAJOR (evidence gap, fixable in text/analysis)**

**Claim attacked:** "DANN's gain tracks how global the shift is ... global alignment
helps a genuinely global shift, exactly as the discrete-drift account predicts."
As written this is a post-hoc reading of two means (+0.067 wk1 vs +0.006 wk16).

**Evidence I computed (per-week paired gains, `results/critics/dann_prepost_week10.json`;
frozen = `results/inference_auditfix/week_1_vanilla_bs64`, DANN =
`dann_fwd_w01_diagonal`, λ=0 = `dann_lambda0_w01_diagonal`):**
- **Pre-week-10** (weeks 2–9, no global event): alignment-only gain (DANN − λ=0) =
  **+0.001** — nothing, exactly what the thesis predicts.
- **Post-week-10** (weeks 10+): alignment-only gain = **+0.071**; total DANN−vanilla
  +0.075. Pre/post difference MWU p ≈ 1e-8 (weeks autocorrelated, so treat as
  indicative, but the profile is a clean step at week 10).
- Week-16 forward: +0.006 (paper). So the asymmetry is real, temporally locked to the
  sensor event, and *within-stream*: the same source model, same year, gains only in
  the sensor regime. This converts the "just-so story" into a passed causal test —
  **the paper currently leaves this decisive decomposition unreported.**
- **QUIC is the weak leg:** the +0.053 QUIC gain is concentrated in weeks 46–47
  (−0.002 / +0.102 / +0.059) and there is **no independent evidence** that QUIC's
  week-46 shift is global — its "globalness" is inferred from the fact that DANN (and
  AdaBN, +0.02–0.06) helped, i.e., from the very quantity being explained. That is
  circular as stated.
- Bookkeeping: the λ=0 control lacks weeks 36–42, so the published +0.058 alignment
  figure is an intersection-of-44-weeks mean. No bias: on all 51 forward weeks
  DANN−vanilla = +0.067, and the missing weeks' gain (+0.081) is *above* average.

**FIX:** (a) add one sentence + the pre/post split to Sec. negtransfer ("alignment-only
gain is +0.001 on the pre-event weeks and +0.071 after it") — data already on disk;
(b) for QUIC, either soften to "consistent with a broad shift (AdaBN's BN-statistics
gain corroborates)" or run the label/feature decomposition of Sec. III on QUIC weeks
45–47 to independently establish that the week-46 shift is broad rather than per-class.

---

## Finding 4 — 20% of teleportation cliffs co-occur with a >50% volume collapse; the sampling-rate confound is unexamined. **MINOR–MAJOR**

**Claim attacked:** teleportations are "genuine, vendor-driven per-class signature
changes" (pure feature shift).

**Evidence:** at each fitted step week, the class's test-sample count ratio
(3-week post/pre) has **median 0.81**, and **20% of degraded classes lose > 50% of
their volume in the same week their F1 cliffs** (2% more than double). CESNET re-tunes
each service's sampling rate every five minutes by prevalence (the paper's own
footnote). A prevalence change therefore changes the sampling rate at the same moment;
if sampling interacts with flow properties (e.g., which subservices/flow-lengths get
sampled), the *sampled* P(X|Y) can move without any vendor-side change. The aggregate
label-only decomposition (Fig. decomp) does not exclude this per-class mechanism,
because it reweights class proportions only.

**FIX (cheap analysis):** for the ~27 cliff classes with volume collapse, test whether
the post-cliff embedding shift survives within matched flow-duration/byte-count strata
(the per-flow features exist in the parquet); or show cliff-week F1 conditioned on
fixed PPI-length bins. If it survives (likely for the marquee cases — eset-edtd's
volume is stable), say so in one sentence; if not for some classes, they belong in the
holiday/sampling-artifact bin.

---

## Finding 5 — The "maintenance reduces to bookkeeping labels for a linear head" sentence outruns its evidence. **MINOR**

**Claims attacked (head-mechanism paragraph, Sec. operational):** (i) "*every*
teleported class remains almost perfectly linearly separable from its confuser (oracle
two-class AUC 0.996)"; (ii) "maintenance reduces to bookkeeping labels for a linear
head, not to retraining representations."

**Evidence (from the project's own `MAINTENANCE_MECHANISM_V2.md`):**
- The AUC 0.996 is **8/8 worst pairs, pairwise** — and the same doc shows pairwise
  separability does *not* transfer to assignment: the promotion-shortfall leak
  (+0.049) exists precisely because "assignment needs one-vs-all separation, the gate
  only exploits pairwise". "Every teleported class" should be "each of the eight
  tested".
- The v5 stack captures **82–85% of its own oracle-bank ceiling**, and the doc
  attributes part of the residual to an explicitly "**embedder-level**" shortfall
  "that richer heads don't fix" — directly contradicting an unqualified "the embedder
  is not the bottleneck / reduces to a linear head".
- The paragraph's own honest caveats (needs ~2 months of accrued drift; doesn't pay on
  the QUIC horizon) mean the reduction currently holds on **one dataset, one backbone,
  one year**. The Week-1 half of the headline (+0.208) is again dominated by
  relabeling through the sensor-artifact regime (Finding 2).

**FIX:** scope the sentence: "on this year-long TLS dataset, maintenance *largely*
reduces to bookkeeping labels for a linear head"; fix "every" → "each of the eight
worst-broken classes tested"; note that ~15–18% of the oracle ceiling remains, part of
it embedder-level.

---

## Finding 6 — Seasonal/transient dips contaminate the degraded ground truth that prices the repair and labeling-cost tables. **MINOR**

**Evidence:** of the 1,847 Week-16 degraded class-weeks (the denominator of
Tables whereitmatters/labelcost), **253 (13.7%) fall in weeks 50–52**, the holiday lull
the paper itself rules benign; and 32/133 degraded classes are transient dips
(Finding 1). A monitor+repair loop is credited for "recovering" class-weeks that would
have recovered by themselves in January, and its label budget includes shots bought for
them.

**FIX:** one-line sensitivity: recompute Table whereitmatters/labelcost rows excluding
weeks 50–52 (and/or transient-dip classes). If the +0.088/+0.102 lifts and the
2.5k–26k budgets barely move, say so; if they move, the current numbers are inflated.

---

## Finding 7 — Class-size/long-tail confound: checked, and the paper's position holds. **(validation, no action required)**

**Evidence:** degraded classes trend smaller (median train share 0.169% vs 0.284% for
stable classes) but the difference is **not significant** (Mann-Whitney p = 0.18), and
degraded classes' reference F1 is high (median 0.868), i.e., they were well-learned
before collapsing. Combined with the spread of step weeks (Finding 1), the paper's
timing argument against the under-training objection is quantitatively sound. Optionally
cite these two numbers in Sec. III instead of arguing only qualitatively.

---

## Finding 8 — The clean-data anomaly ground truth is time-confounded; disclose it. **MINOR**

**Evidence:** in both Week-1 streams the F1<0.6 labeling makes the positive set
"all weeks after week ~10/12" and negatives "the first nine weeks" — so on *clean* data
any statistic monotone in calendar time scores AUROC ≈ 1.0 (which is why every
detector, including MFWDD-style, is near-perfect in panel (a)). The discriminating
evidence is solely the viral-spike condition. The paper implicitly relies on this but
never says the clean task is trivially time-separable.

**FIX:** one sentence in Sec. robustness: "the clean split is separable by any
monotone-in-time statistic; the informative comparison is under the benign stressor."

---

## Overall assessment

The core causal chain survives scrutiny better than a skeptic would expect: the
step-like, asynchronous, per-class character is real for ~3/4 of degraded classes
(carrying ~80% of the lost F1), the class-size confound fails to materialize, and my
new pre/post-week-10 decomposition *confirms* — rather than merely narrates — that
DANN's only alignment gain lives inside the global sensor event. The two genuine
weaknesses are rhetorical overreach ("is abrupt" → "is predominantly abrupt";
"every ... linearly separable"; "reduces to bookkeeping") and headline numbers
(abstract 2.8%/22×, conclusion, W1 repair +0.208) that are earned mostly on the
Modality-1 sensor artifact while the thesis is about Modality 2. All fixes are
text-level or cheap reruns except Finding 4's stratified control, which is the one new
experiment worth running before submission.
