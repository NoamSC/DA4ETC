# N32 (N10 item b8): stronger label-free detectors under the p16 protocol (night run, 15 Nov)

Verdict: **confirms the Sec. 7.2 claim, and makes it stronger.** Energy, conformal credibility and per-app input KS do no better
than the max-softmax drop. None of them gives earlier warning. The QUIC trigger result is unchanged and does not carry over to
CESNET-TLS-Year22. The TLS triggers that do fire now respond to the dataset's two collection artifacts, and recording on them
is no better than a fixed calendar.

## What ran
- `scripts/anatomy/p26_detector_baselines.py` (new) -> `results/anatomy/paper/p26_detector_baselines.json`; cache `results/anatomy/p26_cache/` (428 MB).
  - Extraction:
    - TLS: CPU jobs 1207107 (weeks 16-52) and 1207121 (weeks 0-15).
    - QUIC: GPU jobs 1207104-1207106, 3 x ~10 min. These re-run source_final on every test row. Argmax agreement with the stored preds is >= 0.999999 in every week.
    - The TLS weeks 0-15 inputs came from the existing `scripts/data_prep/lab_labels_input_cache.py` (CPU jobs 1207065-1207080). Its labels match the npz files.
  - Analysis: CPU job 1207150, rc 0.
- **Protocol = p16, imported (no copies):** `P16.evaluate`, `P16.scores`, the same used weeks, the 2-week reference, MINPRED 30, the gated steps (TLS 83, QUIC 28), chance, and the trigger rule.
  - **Reproduction check:** the script asserts that the p16 conf scores are identical. Its conf and shift rows equal NUMBERS D1 exactly (for example, TLS conf > 0.05: 13.4 flags/wk, 23%, 59%).
- Detectors. All use only the static model on unlabeled weeks, with flows grouped by the predicted app:
  - **energy:** rise of the mean -logsumexp(logits).
    - TLS logits are exact: features x head. The full features for weeks 16-52 reproduce the stored softmax.
    - TLS weekly scores use the 10% embedding subsample for weeks 0-52, so that the trigger has pre-deployment weeks.
  - **cred:** Transcend credibility drop. Nonconformity is 1 - p_c, calibrated per class on the source week's labeled held-out flows: training-week labels only.
  - **ks:** mean over the 30 positions of the KS distance of the signed packet size (MFWDD-style per-class input test). `ks_stat` (the sqrt(nm/(n+m)) scaled version) is reported as a variant.
- Operating points:
  - top-M per week, as p16 shift_topM;
  - "matched": the same total number of flags as p16 conf > 0.02 / 0.05 / 0.1.
- Repair value of the new triggers: same K=5, same draws, same eval rows as D3, 3 seeds each.
  - `scripts/analysis/medic_target.py --schedule p26energy|p26cred` (TLS): GPU jobs 1207198 and 1207199.
  - `scripts/anatomy/b1_repair.py --refit --schedule p26energy|p26cred|p26ks` (QUIC): CPU jobs 1207200-1207202.
  - QUIC references: even6/even13 and random6/random13 (10 draws), CPU jobs 1207203-1207224.
  - Both scripts gained only a `p26<score>` schedule choice that reads p26's trigger (+8 / +5 lines; existing behaviour unchanged).
  - `b1_repair.py --sched_summary` was re-run, and repair/schedules_summary.json now holds the new rows.
  - TLS `medic_target.py --summary` was NOT re-run: it builds the dense context. The per-seed files are in points_medic/*_schp26*.
- Total ~1.3 GPU-h.

## Findings

**1. "Which apps":**
- No stronger score beats MSP at the same flag budget. Matched to conf > 0.05:

| dataset | flags/wk | metric | conf | energy | cred | ks | chance |
|---|---|---|---|---|---|---|---|
| TLS | 13.4 | precision | 23% | 20% | 17% | 13% | 5% |
| TLS | 13.4 | step-week recall | 59% | 53% | 51% | 34% | 12-13% |
| QUIC | 2.9 | precision | 40% | 33% | 39% | 30% | 7% |
| QUIC | 2.9 | step-week recall | 61% | 54% | 61% | 39% | 18-28% |

- At the other budgets (TLS 33.6 and 4.7 flags/wk; QUIC 7.0 and 1.0) the order is the same or tied.
- QUIC at 1 flag/wk: cred has 73% precision vs conf 67%. That difference is about 2 flags out of 30, so it is noise.
- QUIC at 7 flags/wk: KS has 75% step-week recall, but its chance level is also higher (44% vs 39%).
- `ks_stat` is worse everywhere.
- QUIC without 2025-W08 (10 events): every score is at 20-30% step-week recall at 2.9 flags/wk (conf 30%).
- Input-side KS is the weakest. Many steps change the model's response more than they change the 30 packet sizes.

**2. "Earlier":**
- The median lag of the first flag is 0 weeks for every score and operating point.
- 3-week lead before the step, at 13.4 flags/wk on TLS:

| score | lead | chance |
|---|---|---|
| conf | 33% | 21% |
| energy | 31% | 23% |
| cred | 30% | 23% |
| ks | 13% | 22% |

- QUIC: every score is at or below chance (7-14% vs 15-22%).
- No detector gives earlier warning.
- (Side note for the orchestrator: on TLS, MSP's own lead is above chance: 69% vs 45% at 33.6 flags/wk. NUMBERS D1's "at chance" reading cites only shift.)

**3. "When", weekly ranking:**
- Every score puts the biggest step week first or second: TLS week 26; QUIC 2025-W08, which KS ranks 2nd behind W12.
- Steps held by the top 5 weeks:

| dataset | conf | energy | cred | ks | chance |
|---|---|---|---|---|---|
| TLS | 38 | 25 | 32 | 27 | 11.5 |
| QUIC | 19 | 19 | 21 | 21 | 4.7 |

**4. Trigger on CESNET-TLS-Year22:**
- **energy fires in 9 weeks:** 25, 26, 27, 28, 38, 44, 50, 51, 52.
- **cred fires in 6 weeks:** 25, 26, 27, 45, 50, 51.
- KS, like conf, never fires.
- The firing weeks are the 22 June measurement artifact (weeks 25-26: 20 of 83 steps) and the December collection event (weeks 50-52, N27). Weeks 51-52 hold 0 steps.
- Recording on the trigger is no better than a fixed calendar:
  - The energy trigger (9 recording weeks, 222 labels/wk) reaches FQ 0.733 / whole 0.776. even9 reaches 0.741 / 0.782 and random9 0.738 / 0.775.
  - The cred trigger (7 weeks, 172/wk) reaches 0.695 / 0.756, below even5 (0.714 / 0.761, 124/wk).
  - Weekly recording reaches 0.770 / 0.808 at 866/wk.
- **The QUIC result does not extend to TLS.**

**5. Trigger on CESNET-QUICEXT-25:**
- **energy fires in conf's 4 weeks plus 2025-W07.** Recording on it (6 weeks, 50 labels/wk) reaches FQ 0.689 / whole 0.754. That is identical to the conf trigger (causal5: 0.689 / 0.754 at 41/wk), and above even6 (0.666 / 0.742) and random6 (0.671 / 0.747; 30 runs).
- **KS fires in 5 weeks:** 2024-W52, 2025-W06, W07, W08, W12. Recording on it reaches 0.680 / 0.751.
- **cred fires in 12 forward weeks.** Recording on it (13 recording weeks, 107/wk) reaches 0.693 / 0.758, the same as even13 (0.692 / 0.758) and random13 (0.688 / 0.754).
- Weekly recording reaches 0.701 / 0.762 at 238/wk.
- **No improvement:** the MSP trigger stays the cheapest point near weekly recording.

## What it means for the paper
- The reviewer's point (b8) is answered. The MSP drop is not a straw man: energy, conformal credibility and input-distribution tests find the same apps, in the same week, with equal or lower precision.
- Two claims stay limited to what we measured. Label-free scores locate the step at its week and give no early warning. The causal trigger works on one QUIC event and not on TLS.
- The TLS triggers that fire do so on collection artifacts. That supports the paper's wider point that a deployment alarm cannot tell a collection change from an application change.

## Proposed paper text (Sec. 7.2, after the detector result; number-light)
> Stronger label-free scores do not change this picture. Replacing the confidence drop with the energy score [liu2020energy],
> conformal credibility [jordaney2017transcend], or a per-application test on the packet-size inputs finds the same applications
> in the same week, with equal or lower precision, and none flags an application before its step (Appendix~X). On
> CESNET-TLS-Year22 the energy and credibility triggers do fire, but in the weeks of the two collection changes in the dataset,
> and recording in those weeks is no better than recording on a fixed calendar.

The bibitems for Liu et al. (NeurIPS'20, energy-based OOD) and Jordaney et al. (USENIX Sec'17, Transcend) must be added and
verified; the KS input test can cite the MFWDD source already used in the related work, if it is there.

Appendix table: TLS and QUIC rows for conf / energy / cred / ks at the matched budgets (precision, step-week recall, 3-week lead,
each with chance) plus the trigger row (fired weeks, FQ vs even / random at the same number of recordings).

## NUMBERS block for the orchestrator (append to D as D4)
```
### D4. Stronger label-free scores (N32, reviewer b8; 2026-11-15)
Script: scripts/anatomy/p26_detector_baselines.py (extract: CPU 1207107/1207121 + TLS inputs 1207065-80 via
lab_labels_input_cache.py; QUIC GPU 1207104-06; analysis CPU 1207150) -> results/anatomy/paper/p26_detector_baselines.json.
Same protocol as D1-D3 (p16 functions imported; conf/shift rows reproduce D1 exactly). energy = rise of mean -logsumexp
(exact logits); cred = Transcend credibility drop (per-class calibration on source-week labeled held-out flows); ks = mean
per-position KS of signed packet size (30 positions), flows grouped by predicted app. Budgets matched to conf > 0.02/0.05/0.1.
| dataset (flags/wk) | conf | energy | cred | ks | chance |   (precision / step-week recall / 3-wk lead)
| TLS (13.4) | 23/59/33% | 20/53/31% | 17/51/30% | 13/34/13% | 5 / 12 / 21-23% |
| QUIC (2.9) | 40/61/14% | 33/54/7% | 39/61/7% | 30/39/7% | 7 / 18-28 / 15-22% |
Median lag 0 for all. Top-5 weeks hold TLS 38/25/32/27 (chance 11.5), QUIC 19/19/21/21 (4.7) steps.
Causal trigger (same rule): TLS energy fires 25,26,27,28,38,44,50,51,52; cred 25,26,27,45,50,51; ks none. QUIC energy =
conf weeks + 2025-W07; ks 2024-W52, 2025-W06,W07,W08,W12; cred 12 forward weeks.
Recording on the trigger (K=5, 3 seeds; FQ / whole): TLS energy 9 wk 0.733/0.776 (even9 0.741/0.782, random9 0.738/0.775);
TLS cred 7 wk 0.695/0.756 (even5 0.714/0.761) [GPU 1207198-99; points_medic/*_schp26*]. QUIC energy 6 wk 0.689/0.754
(= causal5 0.689/0.754; even6 0.666/0.742; random6 0.671/0.747, 30 runs); ks 6 wk 0.680/0.751; cred 13 wk 0.693/0.758
(even13 0.692/0.758; random13 0.688/0.754) [CPU 1207200-24; repair/schedules_summary.json].
Reading: no stronger score is more precise or earlier than the confidence drop; the TLS triggers fire on the two
collection changes and do not beat a calendar; the QUIC trigger is unchanged.
```

## Caveats
- The TLS weekly energy uses the 10% embedding subsample (about 3k-39k rows a week), while TLS conf uses all rows. The per-app energy uses all rows.
- The matched budgets use a whole-year quantile threshold. The comparison between scores is fair, but the matched points are not deployable thresholds.
- Credibility uses source-week labels for calibration only, which is standard Transcend practice. No forward-week label enters it.
- The REPO_MAP needs a line for p26 and its cache.
