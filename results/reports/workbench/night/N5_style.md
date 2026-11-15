# N5: Sec. 7 (drafts/07_medic.tex) fact-check fixes + style, 15 Nov night run

Backup: archive/results/reports/workbench/drafts/07_medic.night_N5.tex. No block was approved; structure kept
(method -> 7.1 main result -> 7.2 detector -> 7.3 realism -> 7.4 ablations). Workbench rebuilt (not published), both \missing render.

## Per block
- S7-1: unchanged (N2 LOW: ECH sentence matches the approved abstract and intro).
- S7-2: "has no detector" -> "has no detector of which applications to record" (N2 note: the CESNET-QUICEXT-25 trigger is a
  label-free signal of when to record). "a few flows" -> "flows" (the headline uses up to a thousand per session).
- S7-3: unchanged.
- S7-4: denominator is now the share in the data the network was trained on, uniform when training balances the applications
  (N2 MED: QUIC uses uniform pi_s; with the bank share the QUIC point is 0.756, not 0.817).
- S7-5: \missing after "mean of three seeds": QUIC from scratch with the full pool has one seed (N2 HIGH; seeds 1-2 running).
  The QUIC reference is now "fine-tuning the source model on the same flows" (N2 MED). The same name is used in S7-6, S7-12 and S7-F2.
- S7-F2 caption: the solid line is named per panel (weekly retraining on all flows on the left; fine-tuning on every pool flow
  on the right).
- S7-6: "four sessions of up to a thousand flows" (N2 MED, ~196k labels/wk). "close to the upper bound" -> "most of the way to
  fine-tuning on the same flows" (0.817 vs 0.847). The header now records 0.817 (QS2 R4), not 0.815.
- S7-8a: "flags come in the week of the step and not earlier" -> "the first flag typically comes in the week of the step"
  (N2 MED: the confidence drop flags CESNET-TLS-Year22 apps before a step above chance, D1 lead 69% vs 45%).
- S7-8c: "Summed" -> "Computed". The rule now "fires in four of the 30 weeks; with the first week, it records five times" (D3).
  New sentence naming the head: schedules use the last layer on five flows per app. The TLS reason is now "the largest
  pre-deployment drop exceeds every later one", replacing the untested "steps spread over many weeks". "no choice ... we tested".
- S7-F3 caption: names the last-layer head on five flows per app; "highest signal" -> "largest confidence drop".
- S7-11: "with the last layer retrained" (all R3 checks use refit heads, per LAB_LABELS_W16.md / COMPARISONS).
  "close to the default lab with the same head".
- S7-12: from scratch on few labels "falls far below [the static model] on CESNET-QUICEXT-25". Verified in the json: 3 seeds,
  0.462/0.495/0.532 at K=5/25/100 vs no update 0.655. These numbers are not in NUMBERS yet, so the text carries a \missing.
  The QUIC full-pool sentence is no longer circular: fine-tuning is a few hundredths above from scratch. "Last layer levels off"
  is now limited to CESNET-TLS-Year22, since on QUIC the last layer rises at the full pool (R4: 0.687 -> 0.803; not in N2).
- S7-T1 caption: "with the last-layer head (block row: against full fine-tuning; --: not run)" (N2 MED).
- S7-8b: "stays within noise" -> "never beats the equal split by more than noise ... with the last layer retrained or the whole
  network fine-tuned" (N2 LOW: hindsight fine-tuning is -0.005, the only positive cell is +0.002).
- S7-9, S7-10, headings: unchanged.

## For the orchestrator / author
- NUMBERS QS2 R4: add the QUIC from-scratch K=5/25/100 points and seeds 1-2 at the full pool. Redraw fig_repair. Then replace
  both \missing. If the 3-seed full-pool mean moves, re-check "most of the way" in S7-6.
- p12 \TabMedic (not edited here): header "macro-F1 change (last-layer head unless noted)"; row "label-free drift detector" ->
  "label-free share-change detector".
- Author: "has no detector of which applications to record" vs the abstract's "without ... a signal for when to retrain".
  The QUIC trigger is such a signal.
- Author: MEDIC is from scratch on both datasets, yet on CESNET-QUICEXT-25 fine-tuning beats from scratch at every budget where both ran
  (K=25, 100, full pool). From scratch also falls below no update at small budgets. A reviewer may ask why from scratch is MEDIC's mode there.
- S7-8a: is "typically" (median lag 0) acceptable, or should the TLS confidence-drop lead be stated?
