# N2: fact-check of Secs. 6-7 (drafts/06_adaptation.tex, 07_medic.tex), 15 Nov night run

Read-only check against docs/NUMBERS.md (Protocol, A5, A5b, A5d, QS2, R1, R3, R4, R5, R6, D1-D3), result files, fig_repair.png,
fig_detector.png, fig_maintenance.png (all 14 Nov 21:56), tabp_paper_tables.tex (\TabMedic). Severity: HIGH = wrong or invalid
evidence; MED = misleading or inconsistent; LOW = wording or style. Checks that passed are listed at the end.

## Sec. 6 (06_adaptation.tex)

- **HIGH | S6-3 | "On a model trained before the exporter update ... that control attributes most of DANN's gain to alignment."**
  Evidence: the only source is the week-1 lambda-0 control (NUMBERS A5d DANN row: "alignment +0.058 of +0.067"). Its output is
  archive/results/inference/dann_alignment_confound.json (archived 2 Nov). It reports **forward accuracy**, not macro-F1, under
  the old benchmark protocol (44 weeks, June 2026). That run predates the clip+mask backbone (no clip/mask setting in
  archive/slurm_files/run_dann_lambda0_w01.slurm), and the Protocol says "Never mix numbers from the old backbone". The result
  also shows alignment helping (+0.058), which works against the section title unless explained.
  Fix: delete the sentence and end the paragraph with "..., was not run for this model, so we do not count its small gain as
  adaptation."

- **MED | S6-1 | "only if the method starts from the static model, or if a matched control ... is run."**
  Evidence: Proteus starts from the static checkpoint (A5d), so under this rule it would count as valid. Yet S6-3 calls it
  unmatched, and A5d flags it because it adds 100 epochs a week on labeled source rows.
  Fix: "... only if the method starts from the static model and adds no training on labeled source rows, or if a matched control
  with the same start, training budget, and checkpoint rule, but no adaptation, is run."

- **LOW | S6-2 | "the five methods with a matched comparison stay at or below it"**
  Evidence: AdaBN is 0.628 against a static score of 0.625 (A5b), so it sits slightly above.
  Fix: "stay level with it or below it".

- **LOW | S6-2 | "keeps most of its F1 on the rows where the updated pool collapses"**
  Evidence: "its" is ambiguous. On the same rows the frozen pool scores 0.572, the updated pool (DE++) 0.157, and static 0.634
  (A5d), so the pool starts 0.06 below static.
  Fix: "... without its self-labeled updates stays far above the updated pool on the same rows, though below the static model."

- **LOW | S6-5 | "a method that adapts the whole model to the week's traffic changes their predictions too"**
  Evidence: this is a mechanism claim that was not measured, and AdaBN only re-estimates normalization statistics.
  Fix: "a method that adapts to the week's traffic as a whole also changes the predictions for them."

- **LOW | S6-F1 caption | "Dashed: weekly retraining with every flow labeled."**
  Evidence: in fig_maintenance.png the dashed line appears only in the left panel, and only for the last 12 weeks. The panel
  titles also carry "(trained on week 16)" and "(trained on 2024-W41)", which is training-week detail (BRIEF caption rule).
  Fix: "Dashed (left, last 12 weeks): weekly retraining with every flow labeled." Ask the orchestrator to drop the training week
  from the panel titles in p10.

- **LOW | S6-6 | "recording each application less often than every week lowers macro-F1, and the loss grows with the interval"**
  Evidence: this repeats S7-11 (R3, table L). The block header already flags it for merging.
  Fix: keep only the first sentence of S6-6.

## Sec. 7 (07_medic.tex): headline, retraining, figure

- **HIGH | S7-5 | "as the mean of three seeds"** and **S7-6 header "QUIC 0.815"**
  Evidence: the CESNET-QUICEXT-25 from-scratch point at the full pool (0.817) is **one seed**:
  results/anatomy/quic/repair/scratch_K1000000_S1_seed0_lr1e-3.json, src_frozen_unif_s 0.8169. Seed 2's file has no
  fq_by_prior yet, and seeds 1 and 2 are still running (SLURM 1203286, 1203287). NUMBERS QS2 R4 gives 0.817 and has no 0.815
  anywhere.
  Fix: after the jobs land, rerun p10 repair() and update QS2. Until then write "(one seed for training from scratch on
  CESNET-QUICEXT-25)" in S7-5 and use 0.817 in the S7-6 header.

- **HIGH (new evidence, not yet in NUMBERS or the figure) | S7-12 | "training from scratch on so few flows barely improves on the static model"**
  Evidence: the CESNET-QUICEXT-25 from-scratch runs at small budgets landed on 15 Nov around 00:15 (3 seeds each,
  scratch_K{5,25,100}_S1_seed*_lr1e-3.json). They score 0.462, 0.495 and 0.532 at 246, 1,115 and 3,819 labels a week, far below
  no update (0.655). fig_repair (drawn 14 Nov) shows only the K=max point and will change when redrawn.
  Fix: "..., while training from scratch on so few flows barely improves on the static model on CESNET-TLS-Year22 and falls far
  below it on CESNET-QUICEXT-25." The orchestrator should add these to QS2 R4 and redraw fig_repair.

- **MED | S7-6, S7-12, S7-F2 | "close to the upper bound we report"; "fine-tuning on every recorded flow reaches the upper bound, slightly above training from scratch"; caption "all flows labeled (solid)"**
  Evidence: on CESNET-QUICEXT-25 the solid line is fine-tuning on every pool flow (0.847, QS2 R4). That run uses the same 77k
  labels a week as MEDIC's point, which is not "all flows" (p10 quic_repair: `top = ft_K1000000`). So S7-12 is circular (it
  "reaches" itself). The gap is 0.03 (0.847 vs 0.817), which is not "slightly" when the static-to-bound span is 0.19. The same
  concept also gets four names (S7-5, S7-6, S7-12, caption).
  Fix: use one name, "fine-tuning on the same flows".
  - S7-6: "... lifts macro-F1 well above both, most of the way to fine-tuning on the same flows."
  - S7-12: "On CESNET-QUICEXT-25, with every flow of the recording pool labeled, fine-tuning scores a few hundredths above
    training from scratch."
  - Caption: "solid: weekly retraining on all flows (left), fine-tuning on every flow of the recording pool (right)."

- **MED | S7-6 | "With four recorded sessions per application each week, MEDIC closes 88% of the gap"**
  Evidence: the point is K=1000 flows per session × 4 sessions per application, about 196k labels a week, or about 1,090 flows
  per application each week (R1 Fig 10 note; p10 `s4` uses K in (1000, 1000000)). "Four sessions" alone reads as a small lab
  effort. The gap definition is the same as in the intro and abstract: anchors 0.6246 and 0.9161, (0.880-0.6246)/0.2915 = 87.6%.
  Fix: "With four recorded sessions of up to a thousand flows per application each week, MEDIC closes 88% of the gap ..."

- **MED | S7-4 | "rescales ... by the ratio of its share in the training week to its share in the bank"; "a model trained on it takes that mix as its prior"**
  Evidence: the CESNET-QUICEXT-25 heads train class-balanced, and the reported numbers use a uniform pi_s
  (`src_frozen_unif_s`, R4 header and QS2 R5). With the bank share in the denominator, MEDIC's QUIC point would be 0.756, not
  0.817 (same json, `src_frozen`).
  Fix: "... to its share in the data the network was trained on (uniform when training balances the applications) ..."

- **LOW | S7-5 | "MEDIC's largest budgets exceed weekly retraining"**
  Evidence: the QUIC weekly-retraining anchors (0.654, and 0.770 with the prior) appear only in the R4 table, which is marked
  "superseded, see QS". QS2 does not restate them.
  Fix (orchestrator): add one QS2 line stating that the weekly anchors are independent of the source (trained per week) and
  remain below 0.817 and 0.847. No text change.

## Sec. 7: detector (D block)

- **MED | S7-8c | "this rule records in four of the 30 weeks"**
  Evidence: the trigger fires in 4 weeks (D2: 2024-W46, 2025-W08, W09, W13). Its schedule records in 5 weeks because the first
  week is always recorded (D3 row "5 (41)"), and fig_detector plots the star at 5.
  Fix: "this rule fires in four of the 30 weeks; with the first week, it records five times and comes close to ..."

- **MED | S7-8c | "On CESNET-TLS-Year22, whose steps spread over many weeks, the rule never fires"**
  Evidence: this is an untested mechanism. In p16_detector.json the TLS threshold (0.0237) is set by a single calibration week,
  the drop from week 0 to week 1 (all other pre-deployment drops are 0.005 or less). The largest forward drop, week 26 (0.0225,
  the measurement-artifact week), misses it by 0.001.
  Fix: "On CESNET-TLS-Year22 the rule never fires, because the largest drop before deployment exceeds every later one, and no
  choice of recording weeks we tested, ..."

- **MED | S7-8c, S7-F3 caption | "comes close to recording every week"; "at the same number of recording weeks it scores above fixed intervals"**
  Evidence: every D3 schedule uses the last-layer head at K=5 (references: TLS 0.770 = R1 refit, QUIC 0.701 = R4 refit), not
  MEDIC's from-scratch retraining. The Protocol requires the head to be named.
  Fix: add "(last-layer head, five flows per application)" to the S7-8c sentence. Caption: "Middle and right: macro-F1 over the
  last 12 weeks, last layer retrained on five flows per application, against ..."

- **MED | S7-8a | "The flags come in the week of the step and not earlier"**
  Evidence: this holds for the share change only (TLS 24% vs 27% chance; QUIC 39% vs 45%). The confidence drop flags TLS
  applications before a step above chance (D1 lead: 69% vs 45%, 33% vs 21%, 12% vs 8%).
  Fix: "The first flag comes in the week of the step; before a step, the share change flags the application about as often as
  chance."

- **LOW | S7-8c | "Summed over all flows"**
  Evidence: the score is the drop of the mean max-softmax over all rows (D2).
  Fix: "Computed over all flows".

- **LOW | S7-F3 caption | "the weeks with the highest signal"**
  Evidence: the plotted green series is the confidence-drop top weeks (TLS 5 = 0.657, QUIC 4 = 0.688, D3 "conf top").
  Fix: "the weeks with the largest confidence drop".

- **NOTE (author decision) | S7-2 "has no detector" vs S7-8c QUIC trigger; abstract "without labels or a signal for when to retrain"**
  The QUIC trigger is a label-free signal for when to record that beats fixed intervals (D3). The S7-2 statement holds for which
  applications to record (R6). Consider "has no detector of which applications to record".

## Sec. 7: table, realism, ablations

- **MED | S7-T1, \TabMedic header | "macro-F1 change vs MEDIC's choice"**
  Evidence: MEDIC now trains from scratch, but no row is measured with from-scratch training. The steering rows and BBSE use the
  last-layer refit (R6 refit oracle/shift/beta 0, R5 refit). The block row is compared with full fine-tuning.
  Fix (p12): header "macro-F1 change (last-layer head unless noted)"; rename the row "label-free drift detector" to "label-free
  share-change detector" to match the prose.
  Caption: "Macro-F1 change when one design choice is replaced, at three weekly label budgets, with the last-layer head
  (block row: against full fine-tuning; --: not run)."

- **MED | S7-11 | "still closes about half of the gap, close to the default lab"**
  Evidence: R3 stress uses the last-layer refit at K=5-100 (44-54% vs 50-57%), not MEDIC's mode, which reaches 88%. Read next to
  S7-6, "about half" looks like MEDIC's own result.
  Fix: "... loses little and, with the last-layer head, still closes about half of the gap, close to the default lab."

- **LOW | S7-8b | "stays within noise of the equal split at every budget"**
  Evidence: no cell is positive beyond +0.002, but full fine-tuning toward steps known in hindsight reaches -0.005 at about 17k
  labels a week (R6). The supported claim is "never above".
  Fix: "never scores above the equal split at any budget".

- **LOW | S7-1 | "once ECH hides the SNI, labels come only from recording known applications"**
  Evidence: this matches the approved abstract and intro. Noted only.

## Checked and consistent (no change needed)

- **88% gap definition.** S7-5 uses the same gap as the intro and abstract v10: static versus weekly retraining on all labels,
  (x - 0.6246)/(0.9161 - 0.6246). The value comes from 3-seed from-scratch runs with 4 sessions (p10 `s4`).
- **A5d TLS flags.** UniAlign and DANN are from scratch, and Proteus has no source-only control. S6-3 states both;
  "both its training and its alignment lower it" matches 0.591, 0.559 and 0.625. DANN (0.646) is the highest TLS method,
  slightly above static.
- **QUIC methods, QS2 A5c and A5d.** UniAlign, AdaBN, DANN and self-training are within 0.02 of static. TENT, CoTTA, DE++ and
  Proteus are 0.26-0.29 below. Every control is below 0.655, and every method falls in 2025-W08 (fig_maintenance).
- **Never-changed applications (S6-5).** TLS figures are from A5. On QUIC, AdaBN, TENT, CoTTA, DE++ and Proteus fall beyond
  their controls. Self-training and UniAlign match their controls (-0.002 and -0.000 vs -0.002 and -0.001). DANN (-0.040) is
  within its controls (-0.033 and -0.042).
- **TLS budget results.** At K=5, fine-tuning closes 54% and from scratch 7%. The last layer plateaus at 68-72%. Prior
  correction adds 0.012-0.039. BBSE is -0.008/-0.004 (TLS) and -0.029/-0.004 (QUIC, QS2 R5). Block retraining is
  -0.003/-0.010/-0.010.
- **Detector (D1-D3).** Precision is several times chance on both datasets. Step-week recall is above chance at every
  threshold. The confidence drop is more precise than the share change at equal flag counts. 2025-W08 ranks first. On QUIC the
  trigger scores 0.689, above fixed intervals (0.675) and every random draw (max 0.677), against 0.701 for recording every week;
  41/238 labels = 17%, about a sixth. TLS never fires, and no tested choice beats fixed intervals on FQ.
- **Citations and references.** Every named method is cited, and all 13 keys exist in paper/refs_downloaded.bib. The labels
  sec:feb17, app:measurement, app:neverchanged, app:classmix and sec:limitations exist in the drafts. The QUIC lr-1e-3 deviation
  is disclosed in S8-4.
- **Style.** No em dashes, "classifier", "shift" or "repair" in the prose.
