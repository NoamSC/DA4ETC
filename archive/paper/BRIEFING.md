# MEDIC paper — briefing (2026-07-13, baseline-campaign session)

*Read this first. Everything below is in `main.tex` / `main.pdf` (10 pages)
and committed; the Overleaf bundle is refreshed. Your 17-item todo drove this
session; every item is resolved or explicitly statused at the bottom.*

---

## 1. The one thing to review first: the headline moved from 37% to 55%

While putting the OWAD baseline on the paper's protocol, its critic found
that **our own 37% mixed two metrics**: MEDIC's 0.700 came from the repair
log (macro-F1 over **all 180 applications**, on the shared 10% evaluation
subsample), but the 0.614/0.851 anchors were **present-application-mask,
full-sample** numbers. Mixed division gave 37% and understated MEDIC by
about 0.04 macro-F1 relative to the other curves.

The paper now uses **one protocol everywhere**: macro-F1 over all 180
applications, every method scored on the identical flows, a buyer's
purchased flows excluded from its evaluation. On it:

- untouched 0.573 / **MEDIC 0.700** / weekly retrain 0.806 → **54.8% ≈ 55%**
- Appendix D regime (crosses the week-10 event): 0.354 / 0.637 / 0.806 → **63%**

Verified twice (independent recompute + the critic's stricter paired mask,
which gives 56%). Sources: `results/critics/owad_baseline_critique.md`,
`figs/repair/maintenance_p2_metrics.json`, generator
`scripts/analysis/fig_maintenance_p2.py`. A `% NOTE` next to the abstract
documents the change in-file. Both maintenance figures were regenerated on
this protocol (`fig_maintenance_p2.png`, `fig_maintenance_p2_both.png`);
the old `fig_maintenance_strategies*.py` scripts hard-code the metric mix —
don't source numbers from them again.

## 2. The baseline campaign (your item 2), all critic-validated

Every implemented baseline ran on the frozen-W16 protocol (weeks 17–52,
same flows); each was then attacked by an adversarial critic before its row
entered Table IV. Full critiques in `results/critics/*_baseline_critique.md`.

| Method | Labels | Whole year | Final quarter | Gap closed | Verdict |
|---|---:|---:|---:|---:|---|
| Untouched model | 0 | 0.645 | 0.573 | — | |
| CoTTA | 0 | 0.634 | 0.566 | −3% | |
| DANN | 0 | 0.650 | 0.575 | +1% | |
| Self-training (chen2025drift recipe) | 0 | 0.615 | 0.536 | −16% | loses **all 36 weeks** |
| DroidEvolver++ (labelless) | 0 | 0.302 | 0.147 | −183% | real self-poisoning |
| UniAlign (training-time) | 0 | 0.664 | 0.577 | +2% | early +0.04 advantage decays |
| Flat weekly labeling | 32,400 | 0.745 | 0.728 | **66%** | strongest baseline; in the paper |
| Hybrid (flags first, spill flat) | 32,400 | 0.732 | 0.704 | 56% | measured, not in the paper |
| **MEDIC (ours)** | 32,890 | 0.726 | 0.700 | **55%** | |
| Retrain every 6 months | 8.26M | 0.698 | 0.733 | 69%* | *retrain lands inside the FQ window |
| Retrain weekly | 297M | 0.803 | 0.806 | 100% | |

Per-method notes:

- **Self-training** (your 2b; NetTTT's literal mechanism is
  architecture-bound to transformer adapters, so the benchmarked recipe is
  chen2025drift's silver-sample fine-tuning, run *gentler* than prescribed).
  The autopsy is the best part: pseudo-labels were **99.6% correct**, yet it
  loses every week — drifted applications never clear the 0.997 confidence
  bar, so the update trains on a drift-free slice and then erases/poaches
  exactly the drifted applications. That is the paper's selection argument,
  measured. (A threshold-fragility control on 4 weeks is still queued;
  the critic pre-verified the direction is not threshold-sensitive.)
- **DroidEvolver++** (your 2c): faithful port with Kan et al.'s exact
  hyperparameters; pool starts healthy (0.868 vs deep head 0.882 on week
  16) and self-poisons from week 17 (only ~51% of accepted pseudo-labels
  correct at 180 classes). The killer control: the identical pool with
  updates disabled ends at 0.51 FQ vs 0.15 updating. Reproduces Kan et
  al.'s binary-task finding at scale.
- **OWAD (your 2e) → became the budget-decomposition story, the session's
  second big finding.** The faithful-as-possible port beat MEDIC (0.716
  FQ), but you ruled its required adaptations disqualifying, so we
  decomposed it: a full grid over spending schedule (targeted-by-flags vs
  flat 900/week) × flow selection (random vs uncertainty) × repair
  machinery (our bank refit vs continual CE). Verdicts, all
  canonical-protocol and independently recomputed (one agent's in-script
  metric inflated its own log by ~0.06 — caught and discarded):
  OWAD's own parts contribute nothing (alarm fires all 36 weeks, its
  selection ≤ random); uncertainty-picking the K=10 shots *hurts* MEDIC
  (0.677 FQ — boundary flows are a biased sketch of the drifted mode);
  our bank refit is the best machinery (continual CE collapses to 0.651
  with targeted purchases); and **flat coverage through our own refit is
  the strongest label policy (0.728 FQ = 66%)**, with the flags-first
  hybrid recovering none of the gap (0.704). The paper now says this
  plainly in IV-B: on a dataset where half the applications drift each
  week, knowing which ones barely narrows the problem; detection's value
  is the per-application information and a bill that tracks drift, not
  the calendar. OWAD is out of the table (credited in Related Work and
  for the update variant we tested). One-page summary:
  `paper/budget_decomposition_report.pdf`. **Open question for you:**
  should the abstract also disclose that flat spending beats targeted
  spending on this dataset, or is the IV-B treatment enough?
- **MEMENTO** (your 2d): **not run — not applicable**, printed in IV-B:
  it is class-incremental learning; its rehearsal + distillation defend
  precisely the stale behavior a repair must overwrite, and its triggering
  event (new-application arrival) never occurs in our fixed-application
  year.
- **HOLMES** (your 2f): **not run — nothing to run.** The critic read the
  CCS'24 paper: the "labeled per-website region update" is a one-sentence
  *proposal* in their discussion section, never implemented or evaluated.
  Our Related-Work sentence was corrected accordingly. (A first agent's
  port did run and scored *below* doing nothing, but the critic rejected it
  as an invention wearing HOLMES's name; it is not in the paper.)
- **UniAlign** (your 2a): ran as a train-better-once baseline — the source
  model retrained with its mean+covariance alignment objective, using the
  reference week's seven days as the S=7 source domains (the paper needs
  multiple labeled domains; days are the only deployment-legal split).
  Result: a genuinely stronger starting model (+0.04 macro-F1 on the first
  deployment weeks) whose advantage decays to +0.004 by the final quarter.
  The paper's sentence attributes the early gain to "robustness bought at
  training time" generically (the run also uses the method's epoch
  ensemble, so alignment vs ensemble is not separated). Its critic PASSED
  the port (losses literal to the paper's equations, days-as-domains is the
  paper's own CICIDS2017 recipe, the ensemble is a core module, numbers
  verified to machine precision) and confirmed the generic attribution is
  honest; the in-text parenthetical now names the full recipe.

## 3. Other changes from your todo

- **Table I** now uses the related-work categories (detection-triggered
  retraining / label-free adaptation / self-training / continuous
  unsupervised fine-tuning / MEDIC) on a **per-year** basis (~48k for
  MEDIC, your item 16). Footnote d states the measured pseudo-label
  mechanism.
- **Related Work moved to Section II** and restructured: each family leads
  with what was tried on traffic/security, general-ML methods are marked as
  such, and a closing paragraph collects the tools **not yet tried on
  encrypted traffic** (two-sample tests, label-free accuracy estimation,
  online label shift) with BBSE named as the component we import.
- **Model-agnostic claim** added without breaking flow: abstract ("MEDIC
  reads only the model's output probabilities and refits only its final
  layer, so it attaches to any deployed classifier"), Sec. III-B, and the
  Conclusion; the WF result is its empirical support.
- **Maintenance figure moved to Results** (your item: "figure 1 to the
  results section"); the t-SNE jumps figure is now Figure 1.
- **Results section written in full**: IV-A detection (threshold/latch
  calibration + the τ-insensitivity table + the viral-spike AUROC test
  0.70/0.63/0.59 + the severity sweep, honestly noting raw entropy is
  marginally ahead under mild natural swings); IV-B maintenance (table
  above); IV-C the new dataset.
- **WF TemporalDrift (your item 11) is IV-C**: Proteus NDSS'26 Tor data,
  102 websites, 9 months, different backbone; MEDIC attached unchanged
  recovers +0.14 macro-F1 by day 270 for ~2,100 labels while TENT/CoTTA/DANN
  track the untouched model. Figure regenerated with paper vocabulary
  (TENT added, "Untouched model", "MEDIC (ours)", no repo jargon).
- **Appendix E (choice of K)** from a fresh K-sweep: K=1 already closes
  42%, saturation at K≈5–10 (55%), and K=25/50 slightly *hurt* — consistent
  with Appendix B's poaching. The bottleneck is which applications get
  flagged, not labels per application.
- **Detection threshold table (IV-A)**: pure detector (exactly what
  Sec. III describes) rerun end-to-end at τ ∈ {0.05, 0.10, 0.15, 0.22}:
  final outcome moves <0.02 macro-F1 across the four-fold range; the
  operating run's two legacy auxiliary rules add 4% flags and +0.004 (one
  disclosure sentence in IV-A).
- **Conclusion written** (55%, WF result, plug-and-play, honest limits:
  shared-layer poaching, no new-application scope).
- **"Repair bank" purged**; abstract says "a handful of labeled flows"; the
  three "too-AI" sentences you flagged are rephrased and the sweep found no
  others; week-10 TODOs resolved (Appendix D final, referenced twice).
- **Bibliography verified entry-by-entry** (your item 14): 30 OK, **16
  fixed** — substantive: the Proteus title (official NDSS title has no
  "Proteus:" prefix), bovenzi's year (2024), LEAF's missing 8th author,
  UniAlign/chen2025drift truncated titles, zhang2025 wrong end page,
  jancicka's venue/title. All nine % VERIFY tags resolved. Table:
  `results/critics/bib_verification.md`.
- **Forks statused (your item 10)**: the 6-month-retrain placement study's
  inference had run but its figures were never rendered — I rendered them;
  weeks 41/42/43 only shift the purple spike, week 42 stays. The
  high-quality t-SNE refit produced no artifacts — it never finished.

## 4. Open items

1. ~~UniAlign critic~~ — PASSED; wording fix applied. All six methods of
   your item 2 are closed: four ran (each critic-validated), two excluded
   with printed justifications.
2. ~~NetTTT threshold-fragility control~~ — done: stricter threshold makes
   the losses *worse* (up to −0.104), one-epoch variant still loses every
   week; §5 of its critique is filled. Not fragile.
3. ~~Push~~ — done (all commits chunked, no co-author lines).
4. Camera-ready toggles unchanged: `\raggedbottom`, the terminology comment
   block, `TODO(camera-ready)` greps, and now the `% NOTE` blocks in the
   abstract and IV-B.
5. Fig. 4 (drift onset) still uses `fig_drift_onset_single.png` and Fig. 5
   caption still says "102 of 133 (77%)" etc. — those anatomy analyses are
   present-mask by design (per-application curves) and were NOT touched by
   the protocol fix, which affects only the maintenance comparison.

## 5. Numbers you can quote (all on the single protocol, verified)

| Claim | Value | Source |
|---|---|---|
| Gap closed, final quarter | 55% (0.573 / 0.700 / 0.806) | maintenance_p2_metrics.json |
| Same, Appendix D regime | 63% (0.354 / 0.637 / 0.806) | same recompute, W1 log |
| Label cost | 3,289 app-weeks × K=10 = 32,890 = 0.40% of one retrain = 0.011% of weekly | detv5 log |
| K sweep (FQ gap) | K=1: 42%, K=5: 53%, K=10: 55%, K=50: 51% | ksweep logs, App. E |
| τ sweep (FQ F1) | 0.685–0.702 across τ 0.05–0.22 | thrsweep logs, Table VI |
| Detection AUROC, viral spikes | ours 0.70 / raw entropy 0.63 / feature-dist 0.59 | auroc_anomaly_results_ref16_mm.json |
| Detection recall / false flags (τ=0.10) | 0.87 / 0.20 | isolation cache |
| OWAD (adapted) | 62% FQ on 32,400 labels, alarm fires 36/36 weeks | owad critique |
| Self-training | −16% FQ, loses 36/36 weeks, 99.6% PL precision | netttt critique |
| DroidEvolver++ | −183% FQ; static-pool ablation 0.51 | droidevolver critique |
| WF TemporalDrift | +0.14 macro-F1 at day 270, ~2,100 labels | WF_TEMPORALDRIFT_SUMMARY.md |
