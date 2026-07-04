# Paper skeleton v2 — reframed around the problem, not the phenomenon

*Draft 2026-07-04. A section-by-section skeleton (bullets, not prose) for a new
framing of the paper. Story arc requested by the user:*

> Deployed models degrade over time → ECH will block large-scale label collection,
> so we can't just relabel-and-retrain → the degradation is happening *because of
> discrete per-class shifts* and we can *see* it label-free → our solution is a
> mechanism that detects and repairs the specific broken classes → here's how we
> built it and what it achieves.

**What changes vs the current paper:** the current paper leads with the phenomenon
("The Illusion of Continuous Drift" — drift is discrete/per-class). The reframe
leads with the **operational problem** (silent degradation under a hard label
constraint) and positions discrete-per-class drift as the **diagnosis that makes a
cheap, surgical fix possible**. Same results, more systems-driven motivation.

*Status of evidence: all CESNET numbers final; closed-world (anonymized) figure +
one corroboration number [PENDING — Allot ours-vs-baseline still computing, slot in
final delta + the maintenance figure]. New figure this session: 2D labels-vs-
performance frontier (`fig_labels_vs_performance`).*

---

## Title (candidates)
- Keep option: something problem-first, e.g. *"Maintaining Encrypted-Traffic
  Classifiers Without Labels: Detecting and Repairing Discrete Per-Class Drift"*
- Retain the "illusion of continuous drift" hook as a subtitle or Sec-I framing,
  not the title, since the reframe leads with the problem.

## Abstract (bullets — DO NOT rewrite the actual abstract; user owns it)
- Deployed ETC models silently lose accuracy over a year.
- The fix everyone assumes (relabel + retrain) is getting *infeasible*: ECH removes
  the SNI side-channel that cheap labels depend on → labels become scarce/expensive.
- Key empirical claim: the degradation is **not** continuous global drift; it is
  **discrete, per-class, asynchronous** "teleportations" (measured: ~77–85% of
  degraded classes are step-like).
- Because it's per-class, we can (a) **detect** which class broke, label-free, with a
  BBSE-corrected entropy residual (ρ=−0.988 vs hidden F1; 2.8% FAR@90, 22× better
  than a global feature-distance detector), and (b) **repair** only that class with a
  few dozen labels.
- Result: near-retrain accuracy at **~3–4 orders of magnitude fewer labels**; the
  only sub-million-label strategy that helps (not harms) in both regimes; reproduces
  on a second, proprietary closed-world dataset (anonymized).

---

## 1. Introduction (problem-first)
- **Hook — silent degradation:** an ETC model deployed on a fixed source week loses
  macro-F1 steadily over the following year (Fig: maintenance curves — deployed line
  decays 0.80→0.57 W16, worse from W1). Operators can't see it: no labels in deployment.
- **The maintenance reflex is breaking:** standard answer = periodically relabel +
  retrain. Two problems: (a) it's indiscriminate/expensive (millions of labels/yr),
  (b) **ECH is removing the cheap-label supply** — SNI/server-name is how these
  datasets are labeled at scale; Encrypted Client Hello encrypts it. So the field is
  heading toward a regime where *you cannot buy labels at scale.* Label-efficiency is
  no longer nice-to-have; it's the binding constraint.
- **Why the obvious label-free fixes fail:** global UDA/TTA (DANN, TENT, CoTTA)
  assume a single global shift; we show they cause **negative transfer** here (accuracy
  ≤ do-nothing). Global "retrain-now" detectors can't name the broken class, so they
  can only trigger full retrains.
- **Our thesis (the diagnosis):** the drift is **discrete, per-class, asynchronous** —
  a few classes "teleport" at different times while the rest stay put. This is *why*
  global methods fail and *why* a surgical fix is possible.
- **Our contribution (the fix):** a label-free per-class **monitor** (BBSE entropy
  residual) + a **targeted repair** (few labels for only the flagged classes). Together:
  detect-and-repair replaces relabel-and-retrain.
- **Contributions list:**
  1. Evidence that ETC drift is discrete/per-class (not continuous global).
  2. A label-free per-class degradation monitor (BBSE-corrected entropy residual)
     that ignores benign volume/label shift.
  3. A targeted few-shot repair (paid-bank linear head, routed) that fixes only
     broken classes.
  4. A full-year, two-regime, two-dataset evaluation + a labels-vs-performance
     frontier showing 3–4 OoM label savings.

## 2. Background & related work
- **ETC models & the SNI-label pipeline; ECH threat** → the label-scarcity motivation
  (cite CESNET datasets, ECH). Make the ECH-erodes-labels point explicit and central.
- **Concept drift in ETC**: prior work treats it as continuous/global; contrast.
- **UDA / TTA** (DANN, TENT, CoTTA, AdaBN): global alignment; our negative-transfer result.
- **Label shift & BBSE** (Lipton, Saerens); online label shift — the tools we adapt.
- **Supervised per-class repair** (HOLMES, ARES): need labels; we don't (except a few).
- Position: we are label-free detection + few-shot per-class repair, drift-aware.

## 3. The problem, quantified: silent per-class degradation
- **Setup / protocol:** frozen source-week model, evaluated forward on every later
  week; two source regimes (Week-1 degraded, Week-16 clean); the two-dataset story.
- **Degradation is real and large in the metric that matters:** micro-acc hides it
  (head-dominated); macro-F1 falls 0.83→0.53; Week-1 source starts at 0.61. (Fig.)
- **You can't see it without labels** — motivates a label-free monitor.
- **It's not volume:** benign label/volume shift must be distinguished from real
  breakage (feature shift) — set up the two-kinds-of-change framing.

## 4. Diagnosis: the degradation is discrete per-class drift
- **The teleportation picture:** classes hold a stable signature for months, then
  jump and stay jumped (Fig: 3 example teleportations + the onset-sorted drift
  heatmap — CESNET and the closed-world `fig_drift_onset_allot`).
- **Quantified:** ~77% of degraded classes step-like on CESNET (80% of lost-F1 mass);
  ~85% teleport / ~70% step-like on the closed-world set — measured, not asserted.
- **Asynchrony:** onsets are spread across the year (staircase), plus occasional
  synchronized calendar events (CESNET week-10 sensor change; closed-world window-23
  domain event) — disclose both, they're not contradictions.
- **Consequence:** a global correction pays only when a global event exists
  (event-locked DANN result: +0.001 pre-event vs +0.071 post, p≈1e-8). This is the
  causal case against global UDA and *for* per-class handling.

## 5. Method: detect, then repair — only where it broke
### 5.1 Detection — label-free per-class monitor
- **Signal:** BBSE-corrected entropy residual of each class's *predicted region*
  (formula: observed region entropy − BBSE-expected region entropy under label shift).
  Rises as hidden F1 falls (ρ=−0.988), silent under benign volume swings.
- **Why BBSE-correct:** separates feature shift (breakage) from label shift (benign).
- **Detector hardening (v2→v5), one line each:** region-death rule (NaN-blindness fix),
  latch/hysteresis, swap-gated shape signal, recall-tuned threshold (false flags cost
  only labels). Recall 0.71→0.92.
- **Result:** 2.8% FAR@90 detection, 22× better than global feature-distance (61%).
### 5.2 Repair — targeted few-shot, routed
- **What we buy:** K≈10 labels per flagged class-week (a few dozen per broken class).
- **The "paid bank":** full labeled source week + every shot ever purchased; a weekly-
  refit multinomial linear head on the frozen embedder replaces the deployed decision
  **only where flagged** (routing).
- **Why routing (key nuance, cross-dataset):** a refit linear probe on frozen features
  sits ~0.09 macro-F1 below the deployed end-to-end head *in-distribution* (the
  universal linear-probe gap — same on both datasets). So on un-drifted classes keep
  deployed; swap in the head only where degradation is flagged. On CESNET's all-drifted
  benchmark this reduces to replace-everywhere; on a timeline with un-drifted stretches
  (closed-world early windows) routing is required. (Ref: HEAD_DEFICIT_INVESTIGATION,
  fig_routing_rationale.)
- **The detector has two roles with opposite cost asymmetries — decouple them
  ("buy broadly, deploy conservatively"):** (i) *where to buy labels / train the head*
  wants high **recall** (catch every degraded class; over-flagging only costs the cheap
  label budget); (ii) *when to override the deployed prediction* wants high **precision**
  (over-flagging a healthy class routes it to the weaker head and costs accuracy — the
  linear-probe gap). Using one threshold for both is the mistake: a high-precision set
  for *training* starves the head of drift labels (degraded gain went negative in a
  same-threshold run). The operating point: train on the high-recall flags, route on the
  high-precision flags. This is a transferable operational principle, not a per-dataset
  hack — and it's the crisp method contribution the reframe should foreground.
- **What we rejected (with evidence):** NCM-only prototype repair (saturates +0.026),
  SVM/MLP/kernel heads (linear is enough), pseudo-label densification, recall-promotion
  (poaches neighbors — joint-validation mandatory), source-eviction/union routing.

## 6. Results
- **Maintenance curves, both regimes, both datasets** (Fig: maintenance strategies;
  closed-world figure [PENDING]): ours holds near-flat / trends up while deployed
  decays; beats every sub-million-label baseline; ties/repairs vs the retrain ceiling.
- **The cost-benefit frontier** (Fig: `fig_labels_vs_performance`): ours reaches
  near-retrain accuracy at ~3–4 OoM fewer labels; TTA spends 0 and moves accuracy ≤0;
  retrains cost 17M–430M labels/yr. Ours is the efficient-frontier point.
- **Where the repair acts** (tab:whereitmatters): degraded-class-week mean F1
  0.35→0.45 (W1), 0.42→0.50 (W16); year-end macro-F1 up; 6–19 more classes kept usable.
- **Detection quality** (AUROC/FAR table; robustness to label-shift severity).
- **Negative transfer of global UDA/TTA** (tab:nt_merged) — the anti-global evidence;
  DANN-diagonal Week-1 exception carried honestly (0.670 at 52 GPU retrains/yr).
- **Second dataset (closed-world, anonymized) — DRIFT-TYPE DEPENDENCE [HONEST CURRENT
  STATE; K=50 probe pending; earlier "ours wins" call was PREMATURE — it came from an
  optimistic IID-store diagnostic, not the real end-to-end run].** What is solid vs open:
  - **SOLID — detection transfers:** the label-free BBSE monitor *correctly detects* the
    closed-world degradation (`fig_allot_monitor_auroc`). The "know WHEN/WHICH broke"
    half of the thesis reproduces on the second dataset.
  - **SOLID — does no harm:** at K=10 the routed repair is neutral on healthy windows
    (early +0.006, quarter −0.003, vs replace-everywhere's −0.12 and CoTTA's −0.10/−0.15).
  - **THE HONEST FINDING — frozen-head repair does NOT recover the closed-world degraded
    regime at K=10 (−0.03 to −0.05).** Unlike CESNET's teleportation drift (which frozen
    few-shot repair *does* fix, +0.086/+0.208), the closed-world degradation is
    **feature-level**: only full network **retrain recovers it (+0.10–0.20)**. A frozen
    linear head carries an intrinsic ~0.10 penalty vs the end-to-end network. An
    IID-store upper-bound diagnostic (0.718 ≈ retrain 0.729) shows recovery is possible
    *in principle*, but the real 10-shot, full-window repair does not achieve it — the
    generalization gap from 10 real shots is the wall. **K=50 probe decides:** if it
    closes the gap → budget limit (ours works with more labels); if not → fundamental
    (feature-level drift needs embedder updates).
  - **The reframed message (robust either way):** *the right maintenance response depends
    on the drift TYPE.* When drift stays in the embedding manifold (CESNET teleportation),
    cheap label-free monitor + few-shot frozen repair suffices. When drift is feature-level
    (closed-world), the monitor STILL tells you when/which to fix, but the fix must be a
    (targeted) retrain, not a frozen-head patch. Our contribution is the **monitor that
    tells you which regime you're in and when to pay** — not a universal cheap repair.
    This is a *scoping* result that strengthens honesty; it does NOT contradict the thesis
    (drift is discrete + per-class on both; detection is label-free on both).
- **Cross-dataset transfer levers explored (method/discussion; several helped, none
  sufficient at K=10):** decouple train-scope (recall) vs route-scope (precision);
  eviction of stale source samples; fresh head refit (CESNET's `--fast` 30-iter warm-start
  under-converges under strong drift — see also the CESNET verify, task 43); paid-bank-off
  to stop false-alarm shots re-polluting the head. These are honest engineering findings
  about *why* frozen repair is hard under feature-level drift.
- **Two distinct reasons a frozen head underperforms** (do NOT conflate): (i)
  in-distribution **linear-probe gap** (~0.09, real at convergence → routing); (ii) on
  feature-level drift, the frozen embedder **cannot represent the post-drift class** well
  enough for ANY head to recover from few shots (→ needs retrain). Ref:
  HEAD_DEFICIT_INVESTIGATION, fig_routing_rationale.

## 7. Discussion & limitations
- **The label-probe gap** as an inherent cost of frozen-embedder repair; when routing
  matters; when full re-embedding might help.
- **Threshold calibration is causal/in-sample** — recalibrate periodically (false
  alarms cost only labels).
- **ECH cuts both ways** — raises the cost of *our* few labels too; the surviving
  asymmetry is the 3-OoM count, not label-freeness. Say this plainly.
- **Single-year, closed-world assumptions; open-set not handled.**
- **Horizon:** the mechanism is a maintenance loop between full retrains, not a
  permanent replacement.

## 8. Conclusion
- Reframe the takeaway: as labels get scarce (ECH), maintenance must become
  label-efficient and surgical. Discrete per-class drift makes that possible: see the
  break without labels, fix only what broke. Detect-and-repair replaces
  relabel-and-retrain at 0.3% of the label cost.

---

## Figure inventory for the reframe (what goes where)
1. **§1 hook:** maintenance curves (deployed decays) — the problem in one glance.
2. **§4:** teleportation examples + onset-sorted drift heatmap (CESNET + closed-world).
3. **§4:** event-locked DANN (causal anti-global).
4. **§5.1:** detector schematic + AUROC/FAR table.
5. **§6 headline:** `fig_labels_vs_performance` (the 2D frontier) — the money figure.
6. **§6:** maintenance strategies, both regimes (CESNET); closed-world version [PENDING].
7. **§6:** where-it-matters table + negative-transfer table.

## Open decisions for the morning
- Finalize closed-world (Allot) numbers into §6 + external-validity claim, after the
  figure + critics land.
- Decide whether the 2D frontier or the maintenance curves is *the* headline figure.
- Whether to keep "Illusion of Continuous Drift" as title vs a problem-first title.
