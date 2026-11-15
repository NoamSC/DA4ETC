# N17: client-disjoint MEDIC evaluation (N10 item b1 / threat d3), TLS

## What was run
- Script: `scripts/analysis/medic_client_disjoint.py` (new) -> `results/critics_repro/lab_labels/client_disjoint/medic_client_disjoint.json`
  (per-week prediction cache in `client_disjoint/preds/`, 108 files).
- `lab_labels_nettrain.py` does not save checkpoints, so each (point, seed, week 41-52) was retrained exactly as `lab_labels_nettrain.run`
  (same bank, selection, seed, HP, week-16 source; its functions reused) and its eval-row predictions stored. Retrain all-rows FQ vs
  stored points_net FQ (frozen prior): ft16 0.7812/0.7879/0.7839 vs 0.7799/0.7836/0.7837; scratch 0.8782/0.8791/0.8780 vs
  0.8812/0.8795/0.8800 (all within 0.004).
- Points (3 seeds each): full fine-tune 16 epochs, K=5, 1 session/app (~890 labels/wk; R1 0.782); full fine-tune 8 epochs, same
  recordings (R6 0.785); from scratch, K=1000, 4 sessions/app (~196k labels/wk; R1/abstract 88%).
- Jobs: GPU 1203542, 1203575-1203579 (ft, 0.6 GPU-h), 1203580-1203615 (scratch, 109 GPU-h on 2080 Ti/3090; far above the 1-3 GPU-h
  estimate because no checkpoints existed); CPU summaries 1203541, 1205236, 1205435, final 1205545.
- Rows: the R1 eval rows (eidx_dense, weeks 41-52, 314,601 rows). Client = the session key's client (SRC_IP; JA3 if missing).
  `rec` (primary) = eval rows of week w whose client is in no recording of the week-w bank (recording weeks <= w-1). Also `rec_src`
  (also not among the 150/app week-16 source rows), `rec_year` (client never recorded in weeks 17-52). Placebo split of the
  same rows: `seen` (client in the bank) vs `future_only` (client recorded only in weeks >= w, a lab-type client the checkpoint
  never saw).
- Static (week-16 model, raw) and the corrected weekly-retraining anchor (raw) scored on the same rows; MEDIC with the frozen
  week-16 prior (R1). Macro-F1 over 180 apps, absent = 0; gap closed = (MEDIC - static) / (anchor - static) on FQ means.
  Absent = 0 scales every model on a row set by the same factor, so the gap closed equals the present-apps version.

## Results (3-seed mean; per-seed in brackets; difference vs all rows with paired client-cluster bootstrap 95% CI, B=200)

| point | rows | n rows (12 wk) | apps/wk | static | anchor | MEDIC | gap closed | minus all rows |
|---|---|---|---|---|---|---|---|---|
| ft 16 ep, K=5 (~890/wk) | all | 314,601 | 175.5 | 0.625 | 0.916 | 0.784 | 54.8% [53.7, 56.0, 54.6] | – |
| | client-disjoint (rec) | 156,407 (50%) | 167.7 | 0.592 | 0.871 | 0.731 | 49.8% [49.2, 50.8, 49.5] | -5.0 pts [-6.4, -4.3] |
| | rec + source clients | 115,000 (37%) | 165.1 | 0.583 | 0.859 | 0.719 | 49.2% | -5.6 [-7.3, -4.9] |
| | never recorded | 143,756 (46%) | 165.7 | 0.590 | 0.862 | 0.722 | 48.8% | -6.0 [-7.8, -5.6] |
| | placebo: seen | 158,194 (50%) | 170.0 | 0.598 | 0.894 | 0.764 | 56.3% | +1.5 [0.6, 2.6] |
| | placebo: future_only | 12,651 (4%) | 120.0 | 0.429 | 0.627 | 0.524 | 48.0% [48.8, 43.9, 51.1] | -6.8 [-8.3, -3.6] |
| ft 8 ep, K=5 | all / rec | 314,601 / 156,407 | | | | 0.783 / 0.729 | 54.4% / 49.0% | -5.4 [-7.0, -4.8] |
| scratch, K=1000, 4 sess. (88%) | all | 314,601 | 175.5 | 0.625 | 0.916 | 0.878 | 87.1% [87.0, 87.3, 86.9] | – |
| | client-disjoint (rec) | 18,364 (5.8%) | 112.2 | 0.386 | 0.571 | 0.547 | 86.9% [86.5, 85.8, 88.5] | -0.1 [-4.0, +0.5] |
| | rec + source clients | 18,337 (5.8%) | 112.2 | | | | 86.8% | -0.3 [-4.2, +0.5] |
| | never recorded | 4,978 (1.6%) | 34.0 | 0.132 | 0.175 | 0.138 | 13.6% (static-anchor gap only 0.043: not informative) | |
| | placebo: seen / future_only | 296,237 / 13,386 | | | | | 85.9% / 97.0% | -1.1 / +9.9 |

Lab coverage behind each point (recording weeks 17-52, mean per week):

| point | sessions widened past the client (ASN-only cell) | recorded clients / week | pool clients / week | share of week's pool rows recorded |
|---|---|---|---|---|
| K=5, 1 session | 13% | 194 | 59,681 | 0.4% |
| K=1000, 4 sessions | 99% | 44,890 | 59,681 | 71% |

## Findings
- **~900 labels/wk (fine-tune, the "about half" point): partial confirm of the optimism.** On rows of clients the lab never recorded
  (half the rows), MEDIC closes 49.8% instead of 54.8% (-5.0 points, CI -6.4 to -4.3; all 3 seeds; 8-epoch ft -5.4). Static and the
  anchor are also lower on these rows, so the gap is computed on matched rows. The placebo locates the loss on client overlap:
  recorded clients score 56%, unseen lab-type clients 48% and never-recorded clients 49%. So about a tenth of the reported
  gap closed at this budget comes from scoring the lab's own users. Still "about half".
- **Headline 88% (scratch, K=1000, 4 sessions): no client-overlap optimism measurable, but the "lab" is not a lab.** Gap closed on
  client-disjoint rows 86.9% vs 87.1% (-0.1 points, CI -4.0 to +0.5). Only 5.8% of rows qualify (18,364 rows, 112 apps/wk), because
  at K=1000 per session 99% of sessions widen past the client to the whole destination ASN-week: the recordings take 71% of each
  week's sampled flows from 45k of its 60k clients. The headline point is therefore labeling most of the network's traffic, not
  recording a few lab devices. This is a bigger realism problem than client overlap and needs the author's decision (finding below).
- Retrained all-rows gap closed: 87.1% (vs 87.7% stored; same rows, retrain noise 0.002-0.003 FQ) and 54.8% for ft16 (R1 54% uses
  the stored 0.782).
- Bootstrap caveat: client-cluster resampling biases macro-F1 downward (rare apps drop out), so the gap's own bootstrap interval is
  unreliable; the paired differences (same draw for all rows and the subset) and the 3-seed spread are the reported uncertainty.

## Needs the author's decision
- The 88% headline (abstract, S7) is "in simulation", but its "sessions" are 1,000-flow draws over each app's ASN-week, i.e. most
  users' flows. Options: (a) keep 88% and state in S7/S8 that at this budget the emulated lab samples most of the network's clients
  (per-week recorded clients 45k of 60k), or (b) quote the lab-realistic budget (~900/wk, about half; 50% client-disjoint) as the
  headline and 88% as the "many labels" end of the curve. Recommend (a) + the sentence below, or (b) if reviewers' "a lab is a
  few devices" reading matters.

## Proposed paper text (S7-11, replaces the first sentence; number-light)
"The emulation is optimistic: its lab clients are real users of the same network, and their other flows are scored too. Scoring
only the flows of clients the lab never recorded lowers the gap closed with a few hundred labels a week by about a tenth, and
recorded clients score higher than unrecorded ones, so the overlap explains the loss. At the largest budget the recordings span
most of the network's clients, so few unrecorded flows remain; on those the gap closed is unchanged."
Optional S8-1 addition: "At the largest budget the emulated sessions are no longer a few devices: they draw from most clients of
each application's server network."

## NUMBERS block (for R3, new bullet)
- Client-disjoint evaluation (2026-11-15; N10 b1/d3; `scripts/analysis/medic_client_disjoint.py` ->
  `results/critics_repro/lab_labels/client_disjoint/medic_client_disjoint.json`; GPU 1203542, 1203575-1203615 (retrain, no stored
  checkpoints; all-rows FQ within 0.004 of points_net), CPU 1205545; R1 eval rows; static and corrected anchor on the same rows;
  frozen prior; 3 seeds). Eval rows whose client (SRC_IP, else JA3) is in no recording of the week's bank:
  ft 16 ep K=5 (~890/wk): 156,407 of 314,601 rows (50%), gap closed 49.8% vs 54.8% all rows (-5.0 pts, paired CI -6.4/-4.3;
  seeds 49.2/50.8/49.5); also excluding source-row clients 49.2%; never-recorded clients 48.8%. Placebo: rows of recorded clients
  56.3%, of clients recorded only later 48.0% -> the drop is client overlap. ft 8 ep: 49.0% vs 54.4%.
  Scratch K=1000 S=4 (88% point, ~196k/wk): 18,364 rows (5.8%, 112 apps/wk), 86.9% vs 87.1% (-0.1, CI -4.0/+0.5). At this budget
  99% of sessions widen past the client (ASN-week cell): recordings cover 71% of each week's pool rows and 44.9k of 59.7k clients
  per week (K=5: 13%, 0.4%, 194 clients).
