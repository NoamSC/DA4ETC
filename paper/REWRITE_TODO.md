# Paper rewrite ledger (2026-07-17) — INFOCOM submission loop

STATUS: all phases complete. main.tex compiles to 10 pages (main text ends at
the bottom of page 9, references exactly fill page 10) — compliant with
INFOCOM's 9-page main-text / 10-page total rule. Zero undefined citations,
zero meaningful overfull boxes.

## What was done (Phase 1 + 2)
- Every section rewritten with paragraph plans, then passed through critic
  subagents (flow, clarity-for-networking-reviewer, AI-writing/honesty),
  fixes applied, ~60 accepted findings total.
- Numbers audited against PAPER_MASTER.md + results/critics JSONs; fixed:
  8.26M→8.28M, "250×"→"~1,700×" (fig 5 caption), estimator-ladder run
  conflation (0.665 vs 0.670 now protocol-tagged everywhere), EM 0.698→0.697,
  abstract 47–62% → 62–66% (+harder regime).
- PAPER_MASTER updates absorbed mid-run (2026-07-17 gap scan): added and
  engaged andresini2021insomnia, kumar2022lpft (justifies head-refit),
  hwang2022lamda (mix-alignment lesson), greco2024driftlens; priority claim
  re-scoped per the guardrail ("per application, without full retraining").
- NEW K→1000 crossover (job 665541, landed 01:03) integrated: Appendix C now
  uses the full-RLLS matched-budget sweep (crossover at K≈10 / ~780
  labels/wk; no regression K=25–100, mild dip at K=250); old K-table removed.
- Adversarial 3-reviewer panel (networking / ML / hostile R2): verdicts
  weak-accept, weak-accept, borderline. All wording-fixable weaknesses
  applied: AdaBN contradiction in contribution 5; label accounting stated
  both ways (4,916 episode / ~28.6k upper bound) in Sec. IV-B; Eq. (1) null
  assumption stated; "built to ignore swings" → "designed not to fire";
  threshold-needs-no-labels claim tied to WF's label-free calibration;
  preprocessing footnote now notes the corrected model still loses ~0.3
  forward, so drift is not a preprocessing artifact; WF scope honesty
  (mix correction untested there, +0.001 vs +0.014 injected); Pešek et al.
  differentiated next to the priority claim.

## Experiments the reviewer panel wants (NOT wording-fixable — decide before submission)
1. Budget-matched frugal retraining baseline: full retrain / fine-tune on
   ~47k labels/yr (MEDIC-wide's budget). Biggest remaining attack surface.
2. Seed variance for the maintenance curves: narrow 0.718 vs wide 0.727 is a
   0.009 gap with no error bars; rerun repair loop over ≥3 seeds (CPU job).
3. TENT/CoTTA batch composition: confirm within-week batches were shuffled;
   one shuffled-batch closed-world run defuses the correlated-batch confound.
4. Optional: label-free tau calibration on CESNET (reference-week mean+2σ,
   as done on WF) to fully close the hindsight-calibration critique.

## FIGURE_UPDATES — DONE 2026-07-17 (each by a subagent; NO existing file
## overwritten; new assets in paper/figs/, scripts in the job tmp dir)
1. DONE fig_medic_prior_maintenance_family.png (Fig. 7 now points here):
   family labels, no debug title, larger fonts, numbers box relabeled.
2. DONE fig_maintenance_p2_family.png (Fig. 5 now points here): legend
   MEDIC-narrow (ours) / MEDIC-wide (ours); the MEDIC-narrow curve was ALSO
   swapped to the canonical full-RLLS series (old figure plotted the
   pre-RLLS variant, FQ 0.7005; now 0.7184, matching Table III).
3. DONE fig_drift_onset_single_big.png (Fig. 2 now points here): fonts +35%.
   Generator found at scripts/scratch/fig_single_panel_variants.py.
4. DONE (asset only, not included — no page space):
   fig_medic_k_crossover_family.png, K=1..100 budget crossover from the new
   medic_k_crossover.json, crossover marked at ~780 labels/week.
   FIGPLACEHOLDER comment in Appendix C points at it.
5. Still open if ever restored to the paper: hero panels (a)/(c)/(d),
   fig_wf_maintenance_v2 ("MEDIC"→"MEDIC-narrow"), fig_wf_osr_maintenance +
   fig_cost_quality_curve family relabels.

## Cut for the 9-page limit (all commented out in main.tex, restorable)
- Figures: class-drop recall grid, step-vs-ramp anatomy, DANN-vs-untouched,
  week-10 decomposition (ref01), two-regime maintenance panel, WF
  maintenance curve; hero panels (a)(c)(d).
- Tables: threshold-sweep table (now one sentence), K table (now prose with
  the NEW crossover numbers).
- References dropped (single-use, adjacent cite retained): seddigh2019,
  bahramali2023, zhang2025cilmtc, kirkpatrick2017ewc, barbero2022,
  settles2009, baby2023.

## Round 2 (2026-07-18): three new master experiments + 6-critic sweep
- INTEGRATED the three new PAPER_MASTER results:
  1. Budget-matched frugal fine-tuning (reviewer exp #1): new paragraph in
     Sec. V-B. FT at wide budget 0.698 < both members; sweep 0.612..0.772
     at 137..7200/wk (5-wk subset, single seed, tagged); crosses narrow
     ~1,800/wk, wide 2-4x wide's budget. Positioned "refit owns low-label
     regime, FT is the high-resource option".
  2. Seed variance (#2): one sentence, narrow 0.718+-0.001 vs wide
     0.727+-0.004, wide ahead 5/5 seeds.
  3. Label-free tau on CESNET (#4): threshold-calibration paragraph now
     shows label-free 0.018 -> FQ 0.736 vs tuned 0.718 (~2x flags), so the
     result does not rely on hindsight tuning.
  Also: TENT/CoTTA batch-composition (#3) defused in a Sec. III
  parenthetical; backbone passage rewritten with bootstrap-tau numbers
  (attn narrow 0.750 / wide 0.755; FS-Net narrow 0.664 / wide 0.647),
  reported per-member and honest that wide wins on the Transformer;
  DF backbone left as % TODO(EXPERIMENT DF-backbone) (job 666673 pending).
- Ran a 6-critic sentence-by-sentence sweep (WRITING_RULES.md clusters
  A-F). Applied all honesty/number/flow findings: dropped the forbidden
  "mix-recovery" reading of the FT-sampler result (master says regularization,
  not prior recovery); fixed 8.3M->8.28M; made the App C coverage claim
  qualitative (0.709, not "two thirds of wide's edge"); QUIC horizon note;
  Tor 2-seed/idealized caveat into body; conformal/ATC task-switch clarified;
  entropy glossed at first use; bank->pool; "wild flows" reworded.
  Skipped the pedantic A-cluster "applications degrade vs model breaks"
  rewrites where they read worse than the shorthand.
- Dropped sculley2015debt + shahraki2022alntc (single-use, adjacent cite
  retained) to make room for the new liu2019fsnet cite; 48 bibitems.
- Layout held: 10 pages, appendices end on page 9, refs fill page 10, 0
  undefined, no overfull >1pt. Shrank fig_maintenance to 0.74\linewidth.

## Round 3 (2026-07-18): more master exps integrated
- Paired-bootstrap CI (`fq_tie_bootstrap.json`) folded into the seed sentence
  (Sec. V-B): "two variance checks" = 5-seed std (0.718±0.001 / 0.727±0.004)
  PLUS week-level paired bootstrap gap +0.010, CI95 [+0.006,+0.014], wide
  11/12. Answers the "only seed-std reported" rigor critique.
- Efficient-FT survey (`ft_methods/`, `ft_lpft_fsnet.json`): one sentence in
  the FT paragraph — parameter-efficient + forgetting-regularized variants
  (LP-FT/EWC/surgical/LoRA) all 0.620-0.685, <= plain-FT <= MEDIC. Cites only
  the already-defined kumar2022lpft (LP-FT); others by category, no new bibitem.
- Retrain-from-scratch (`budget_matched_retrain_scratch/`): one clause — 47k
  labels from random init reach 0.599 = do-nothing; "labels adapt a pretrained
  backbone, not build one". Isolates the pretrained backbone.
- DF backbone (job 666673) LANDED but EXCLUDED from the submission text: the
  TODO comment is resolved to say so (single-seed, weak 49% backbone where
  narrow 0.193 < do-nothing 0.224; master "not evidence, report honestly").
  Two-backbone claim (ARES+FS-Net) unchanged. Re-add only after >=2-seed rerun.
- Layout: additions pushed to 11 pp; reclaimed by shrinking 5 figures
  (prior 0.72->0.60, maintenance 0.74->0.66, drift_onset 0.66->0.62, combined
  0.68->0.64) and tightening the week-10 appendix (dropped scaffolding
  sentences, no content lost). Back to 10 pp, content ends p9, refs fill p10,
  0 undefined, no overfull >1pt, no banned prose words. NO new citations added.

## Pending hooks (updated after PAPER_MASTER 10:54 refresh)
- IN (Sec. V-A): conformal Transcend-style credibility (AUROC 0.890) and
  ATC (localization 0.897, +2.5–3.3-point optimistic global bias) — both
  below MSP/the residual; related-work paragraph reworded ("largely
  untried" + we measure two representatives).
- Cross-backbone: attention IS in Sec. V-C but now credited to "the same
  detect-and-repair loop" (0.751–0.755), NOT to MEDIC-narrow — the master
  flags the attn narrow threshold as degenerate (tau→0, spent ~45.8k
  labels ≈ wide budget), so narrow label-efficiency there is NOT
  demonstrated. Bootstrap-threshold fix + uniform 3-backbone rerun in
  flight (DF/FS-Net also TIMEOUT); tighten when they land (comment in tex
  marks the spot). Do NOT quote backbone narrow-label counts until then.
- labelfree_tau_w16.json (another agent): calibration value only
  (tau_rlls=0.018 vs hindsight 0.228); needs the end-to-end rerun before
  it can defuse the panel's hindsight-calibration point in text.
- Repro note on BBSE hard-label form kept as a comment in Appendix A
  (restore if space allows).
