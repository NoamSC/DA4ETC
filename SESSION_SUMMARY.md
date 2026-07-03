# Session summary — from "why does maintenance degrade?" to a validated mechanism

*2026-06-30 → 2026-07-03. Companion docs: `MAINTENANCE_MECHANISM_V2.md` (mechanism),
`REPAIR_BAKEOFF_RESULTS.md` (repair arc), `PAPER_CRITIC_ROUND.md` (critic round).
~30 commits, local-only (push pending your call). Paper: 16 pp, builds clean.*

---

## 1. The problem

The paper's maintenance loop (BBSE monitor + few-shot NCM prototype repair) worked but
modestly: catalogue macro-F1 still decayed all year (0.71 → 0.65 *with* repair), and in
the cost table our correction barely separated from "do nothing". Two questions drove
the session: **why does performance keep degrading if we cleanly fix broken classes?**
and **why are we far from the oracle** — given the frozen embedder separates every
broken class from its confuser at AUC 0.996, so near-full repair is possible in
principle?

## 2. The diagnosis

![oracle repair simulation](figs/repair/fig_oracle_repair_sim.png)

**The decay is an engineering gap, not a property of the drift.** Simulated
oracle-quality repair + detection makes the year *flat* (slope −0.0005/wk).
Decomposition of the year-end deficit: **repair quality +0.092** > **detection
+0.061** ≫ irreducible drift ≈0.02/yr.

![gap anatomy](figs/repair/fig_oracle_gap_anatomy.png)

- **Detection failed structurally** (left panel): 32% of missed degradations are
  *region-death* — the monitor's score is literally **NaN** exactly when a class
  collapses hardest; 33% are *confidently-wrong* — invisible to any entropy statistic,
  and BBSE-correcting the shape signals that do see them destroys exactly that
  sensitivity (a structural tension we quantified).
- **Repair failed architecturally** (right panel): per-class patches on an NCM
  decision saturate at **+0.026** — coverage and promotion-shortfall leaks. En route we
  caught a methodological trap worth remembering: **per-class recall metrics are
  poaching-blind** — SimpleShot's "+0.18 recall win" evaporated to −0.003 under joint
  validation (the recall was stolen from neighbour classes).
- **Capacity was never the bottleneck:** linear beats MLP/RFF/kernels on the same
  data everywhere; the levers were *which labels* (current-week positives + clean
  historical negatives; each alone fails) and *inter-class competition* (one
  multinomial head vs 180 pairwise patches).

## 3. The solution — mechanism v2, iterated to v5

![mechanism schematic](figs/repair/fig_mechanism_schematic.png)

**Detector v5:** BBSE entropy residual at a **recall-tuned** threshold OR
region-death, latched until recovery (recall 0.71 → **0.92**; over-flagging costs only
labels, never quality) → **K=10 current-week labels** per flagged class-week → a
**weekly-refit multinomial linear head** on the frozen embedder, trained on the
accumulating **paid bank** (full source week + every previously purchased shot —
recency is an asset, never evict). Warm-started convex fit, seconds–minutes per week.
Closed as dead ends with evidence: routing, source-eviction, union-mode, SVM (3
levels, incl. a fair tuned rematch), MLP/kernel heads, pseudo-label densification,
recall-promotion, CUSUM-style temporal detectors.

## 3b. The final mechanism, spelled out — and how it compares

### Detection (final = detector v5)
Flag class `c` in week `t` if **any** of:
1. **BBSE entropy residual** of `c`'s *predicted region* exceeds a **recall-tuned**
   threshold (0.10; the region = flows the model assigns to `c` — label-free). Tuned
   low deliberately: a missed break costs full accuracy, a false flag costs only K
   labels. Deployment note: calibrate causally and **recalibrate periodically** (the
   score scale drifts).
2. **Region-death:** `c` had a healthy populated region at reference but its
   predicted-region count falls below 20 now — total collapse otherwise yields an
   *undefined* residual (NaN), making the deepest breaks invisible by construction.
   Reported as "collapsed-or-vanished" (a truly vanished app costs nothing to verify).
3. **Latch:** once a class fires, it stays flagged every following week until its
   residual is *finite and* below the release threshold 0.15. Two design points:
   (a) **hysteresis** — release (0.15) sits below trip (0.216/0.10), so a class
   hovering near the threshold doesn't flicker on/off week to week; (b) **NaN
   holds the latch** — an undefined score (dead region) is silence, not evidence
   of recovery, so a still-broken class keeps buying its K shots. Rationale:
   teleports persist; releases are earned, not assumed.

| detector (Week-16) | recall | healthy bleed | end-to-end value (head, vs deployed) |
|---|---|---|---|
| uncorrected entropy | high AUROC clean, **floods under label shift** (up to 0.48) | — | unusable |
| MFWDD (embedding drift) | caps at 0.62 | 0.79 at that recall | can't isolate → full retrain |
| BBSE residual (paper's base) | 0.710 | 0.049 | +0.0747 |
| v2: + region-death + latch | 0.826 | 0.083 | — |
| v3: + swap-gated shape | 0.871 | 0.085 | +0.0787 |
| v4: + adj_tv (shift-invariant) | 0.883 | 0.091 | +0.0784 (no head gain) |
| **v5: recall-tuned threshold** | **0.915** | 0.211 | **+0.0857** |

**What changed at each step** (each version = previous + the listed rule, OR'd):
- **base → v2** *(fix structural blindness)*: added (i) **region-death** — flag
  when a class with a healthy reference region has <20 predicted samples now;
  the residual is NaN exactly there, so total collapse was invisible to the
  score alone (32% of all missed degradations); (ii) the **latch** (above) —
  the base detector re-decided every week independently, so one noisy
  under-threshold week silently cut off a still-broken class's label supply.
- **v2 → v3** *(catch confidently-wrong cells)*: added two label-free *shape*
  signals for cells where entropy stays low because the model is confidently
  mislabeling: (i) **swap score** — BBSE-estimated volume loss of class `c`
  paired with a matching gain by an *emergent confuser* (a class whose mean
  softmax mass inside region `c` rose vs reference); fires when both sides of
  a swap are visible; (ii) **margin-drop** of the region's top1−top2 softmax
  margin, *gated on swap > 0* — margin alone bleeds on benign shift; requiring
  a corroborating swap keeps bleed flat (0.083 → 0.085).
- **v3 → v4** *(shift-invariant shape)*: added **adj_tv** — total-variation
  distance between region `c`'s observed mean softmax row and its
  BBSE-composition-*expected* row (same mixture weights as the entropy
  residual, applied to the whole softmax vector instead of the scalar
  entropy). Gained recall (0.871→0.883) but **zero end-to-end value** — the
  extra cells are ones repair can't exploit.
- **v4 → v5** *(threshold economics, no new signal)*: OR'd a second, much
  lower trip threshold on the *same* residual (R_corr > 0.10 vs the calibrated
  0.216). Justified by the cost asymmetry: a missed break costs full accuracy
  for weeks; a false flag costs 10 labels. Bleed 0.091→0.211 — and the head
  turns that over-flagging into +0.0857, the best end-to-end value.

Lesson: past v3, *new signals* stopped paying (v4's extra recall targets cells the
repair can't exploit) — the lever was the **threshold economics**: over-flagging is
nearly free once repair consumes flags cheaply. Residual limit: ~9% of degraded
cells (small drops, no volume/shape footprint; a supervised probe still separates
them, no label-free rule tested does).

### Repair (final = weekly-refit linear head on the paid bank)
For every flagged class-week, buy **K=10 labels** of that class from the current
week. Maintain the **paid bank** = full labeled source week + every shot ever
bought. Refit a **multinomial logistic-regression head** (linear probe on the frozen
embedder; warm-started convex fit, seconds–minutes) on the bank each week; it
replaces the deployed softmax head's decision. That's the whole mechanism — no
gates, no routing, no per-class patches.

| repair mechanism | key number | why it lost / won |
|---|---|---|
| Do nothing (deployed frozen softmax) | decays 0.80→0.57 (W16) | the baseline |
| TTA (TENT/CoTTA/BN-stats) | *negative* transfer both regimes | global update damages the stable majority |
| DANN-diagonal (UDA) | 0.670 W1, ≈0 W16 | zero labels but 52 transductive GPU retrains/yr; only pays for the one *global* event |
| NCM prototype repair (paper's original) | +0.026 / +0.070 | restores degraded classes only to ~0.47 vs healthy 0.84; per-episode patching can't keep up |
| Per-class discriminative gate family | ceiling **+0.026** | fixes precision only; coverage + promotion-shortfall leaks |
| SimpleShot / multi-prototype / transductive NCM | +0.18 per-class recall → ≈0 joint | **poaching** — per-class recall is blind to stolen neighbours |
| SVM head (fair, tuned) | −0.007 vs LR at 5× fit cost | multinomial coupling beats max-margin here |
| MLP / kernel-feature heads | −0.01…−0.09 vs linear | geometry is linear; capacity only overfits |
| Routing / source-eviction / union-mode | ≤ head alone | the head already beats deployed even on old modes |
| Pseudo-label bank densification | ≤ +0.004 | confident pseudo-labels carry no new boundary information |
| **Weekly-refit linear head (final)** | **+0.086 / +0.208** | native 180-way competition + accumulating real labels; stable classes rise; W1 slope positive |

Why this pairing works: detection is tuned for **recall** because the head makes
flags cheap to consume (10 labels each) and false flags harmless to accuracy; the
head converts those labels efficiently because inter-class competition is resolved
in one convex model rather than 180 fragile patches.

## 4. The results

![grand comparison](figs/repair/fig_grand_comparison.png)

Full-year, **held-out** eval, against the **deployed frozen model** (= do nothing):

| regime | today's repair | **final mechanism (K=10)** | oracle-bank ceiling | captured |
|---|---|---|---|---|
| Week-16 (clean) | +0.026 | **+0.086** | +0.104 | **82%** |
| Week-1 (degraded) | +0.070 | **+0.208** | +0.245 | **85%** |

At ≈20–30k labels/yr (≈0.3% of one retrain): **~3× today's value at a comparable
budget**. Stable classes *rise* everywhere; the Week-1 trajectory **trends upward**
as the bank compounds while every alternative decays. Audited: seed noise ±0.003,
lag-1 causality clean, Week-1 = selection-untouched confirmation, quick-run/full-year
output collision found (user-caught) and fixed at root. Remaining gap, decomposed and
sum-checked: **75% fresh-label density** (real labels on flagged class + confusers —
every label-free trick fails) and an embedder-level residual that richer heads don't fix.

## 5. The critic round (four research critics + figure pass)

**Verdict: the science holds.** The thesis survived four adversarial lenses
(causal, methodological, baseline-fairness, generalization) — and the critics
*strengthened* the paper with three new results, now added:

![drift anatomy](figs/critics/fig_drift_anatomy.png)

- **77% of degraded classes are genuinely step-like** (80% of lost-F1 mass) —
  "predominantly abrupt" is now a measured claim, with the gradual minority and the
  week-50 holiday cluster disclosed.

![event-locked alignment](figs/critics/fig_alignment_event_locked.png)

- **Alignment gain is event-locked:** DANN's alignment-only contribution is +0.001
  before the week-10 sensor event vs **+0.071 after** (p≈10⁻⁸) — the cleanest causal
  test that global correction pays only when a global event exists. Plus: the flagship
  cliff happens across **one midnight** (day-level check), and the sampling-tier /
  class-size confounds are refuted.

![honesty panels](figs/critics/fig_honesty_panels.png)

- **Honesty fixes applied** (commits `29e68cf2`, `d13b6d46`): causal threshold
  calibration triples false alarms (4.9→14%, recall holds — caveat now in the paper);
  label budgets shown under every accounting (contrast is accounting-invariant);
  the DANN-diagonal Week-1 tie (0.670) carried openly with its true costs;
  FAR@95 disclosure; ECH cuts-both-ways; head-claim scoping.

## 6. Also fixed this session (user-caught items)
- **Retrain idealisation:** the week-10 cliff is a *calendar* event, not aging —
  correction strengthened the retrain baselines and killed a false "matches 2×/yr
  retrain" claim before it shipped.
- **SVM fairness:** the initial "2× worse" verdict was an unfair default-C test;
  the fair answer is "−0.007 at 5× the cost" (LR stays, honestly).
- **Partition hygiene:** CPU-only jobs → `cpu-killable` (encoded in CLAUDE.md, the
  slurm skill, and all job files).

## 7. Open items (ranked, recipes in `PAPER_CRITIC_ROUND.md`)
1. **Label-matched control**: fine-tune the *deployed* head on the same paid bank —
   the one baseline a reviewer will demand for the head claim.
2. **QUIC viral-injection monitor run** from existing npz.
3. Abstract decisions (FAR provenance wording) — **yours**, per standing instruction.
4. Cache-only reruns: whereitmatters de-clip, holiday sensitivity, DELTA_DEG sweep,
   byte-matched cliff check.
5. Push decision: ~30 commits local.
