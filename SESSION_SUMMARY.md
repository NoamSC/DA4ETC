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
