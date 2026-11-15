# N18: fixed-client-panel anatomy on CESNET-TLS-Year22 (N10 item a2, threat d2)

Verdict: **confirms** (with one caveat). On fixed clients, the step share, the lost-F1 share and the per-app drop match all flows once
sample size is matched. Client churn (semester, summer) does not make the steps.

## What ran
- Script `scripts/anatomy/p21_client_panel.py` -> `results/anatomy/paper/p21_client_panel.json` (SLURM cpu-killable, job 1203564,
  5.5 min, rc 0; superseded smoke run 1203540, same output path). Log `results/anatomy/logs/p21_panel-1203564.out`.
- Rows: static week-16 model (`results/inference/cesnet_mm_repro_w16_vanilla`), 10% test sample (`meta_full`), weeks 16-52, the A1 rows.
  The all-flow fits reproduce A1 exactly (137 degraded, 83 step, 15 apps in the 22 June cluster; JSON `a1_check`).
- Per degraded app: anchor t = its step-model changepoint on all flows (first week at the new level; for ramp apps the same best
  changepoint = matched pseudo-step week). Windows [t-3, t-1] and [t, t+2]. Same rule as A1 (BIC step vs ramp, gate 0.10,
  Ntrue >= 30, >= 15 weeks). Degraded set and lost-F1 weights = all-flow A1.
- Panels:
  - `panel_any` (main; the reviewer's definition): source codes with any flow in both windows; every row from them.
  - `panel`: source codes with a flow *of the app* in both windows. This panel shrinks the false-positive pool to those clients'
    other flows, so it mutes precision-driven drops by construction.
  - `_noheavy`: minus the 1% of source codes with the most flows (>= 75 flows in the sample; they carry 73% of flows, likely
    NAT or shared addresses).
- Matched control `thinned`: the all-flow counts are binomially thinned each week to the panel's size (10 seeds). Clients are left
  free to churn. This gives the step share expected from smaller samples alone.

## Numbers (TLS w/o 22 June artifact steps = paper headline column; all apps in brackets)
| | apps fittable | step share: all flows (same apps) | step share: panel | step share: thinned control | lost F1 in steps: all / panel / thinned |
|---|---|---|---|---|---|
| panel_any | 117 [129] | 55% [59%] | 51%, 60 of 117 [54%, 70 of 129] | 54% [58%] | 65% / 62% / 64% [69 / 65 / 68%] |
| panel (app clients) | 112 [122] | 54% [57%] | 42% [44%] | 41% [44%] | 63% / 50% / 53% [67 / 53 / 57%] |
| panel_any_noheavy | 84 [90] | 50% [53%] | 44% [47%] | 48% [51%] | 58% / 49% / 57% [61 / 52 / 59%] |
| panel_noheavy (underpowered) | 20 [22] | 45% [50%] | 40% [45%] | 36% [42%] | 62% / 52% / 55% |

- On every panel, the panel step share is within 1-6 points of the thinned control. The gap to all flows is sample size, not
  clients.
- Shuffled-week null on the panel series: 8-9% (p 0.003, 300 permutations, floor). Panel steps are not noise.
- Paired 2x2 (panel_any, w/o 22 June): 55 apps step on both, 9 on all flows only, 5 on the panel only, 48 on neither. Of the 55, 53 step
  in the same week (+-1).
- Per-app drop in the step window, pooled 3 weeks before vs 3 weeks after, panel_any vs all flows: F1 Pearson 0.96 / Spearman 0.90
  (n 122). Median drop 0.132 vs 0.135; median ratio 1.00; 90% of apps keep at least half the all-flow drop. Step apps only: r 0.96
  (n 68). Recall: r 0.95 (n 122). With all apps: F1 r 0.95 (n 137).
- App-client panel: recall drop r 0.85 (n 122), median per-app ratio 0.98. F1 r 0.80, ratio 0.73 (the muted false positives).
- Light clients (noheavy): drops are smaller than on all flows (median 0.105 vs 0.138). The light-client control without a panel
  shows the same (0.110; r 0.95, n 120). So this is a composition effect, not churn.
- Academic calendar (weeks 26-28, 35-40, 51-52): of the all-flow steps in these weeks, panel_any keeps 17 of 22. Elsewhere it keeps
  38 of 42. On the app-client panel: 14 of 21 vs 25 of 39. The steps that disappear on the panel do not concentrate in semester or
  summer weeks.
- Coverage: panel_any holds a median 86-88% of each app's window flows (app-client panel 55-58%; panel_any_noheavy 14-16%).

## Caveat
Source codes are anonymized addresses. The heaviest 1% (73% of flows) are likely NAT or shared addresses, and the users behind them
can still change. Without them (panel_any_noheavy, 84 apps), the result holds against the thinned control (44% vs 48%) and the
light-client control (r 0.95). But it rests on 14-16% of the flows.

## Proposed paper text (Sec. 4 robustness or Sec. 8 threats; number-light)
"The steps are not a change in who uses the network. When we keep only clients seen in the three weeks before and the three weeks
after each application's step, the same applications step in the same weeks, and each application loses as much F1 as on all
flows. This holds once the panel's smaller sample is accounted for, and without the busiest shared addresses (Appendix X)."
(Numbers belong in tab_robustness: one row "fixed-client panel: 51% (54% at matched sample size), 62% of lost F1".)

## NUMBERS block for the orchestrator (A1, after the robustness panels)
- Fixed-client panel (reviewer a2; `scripts/anatomy/p21_client_panel.py`, job 1203564, 2026-11-15 ->
  `results/anatomy/paper/p21_client_panel.json`; A1 rows, all-flow fits reproduce 137 / 83 / 15). Panel = source codes with flows
  in both [t-3, t-1] and [t, t+2] around each degraded app's changepoint (ramp apps: their best changepoint); same rule.
  w/o 22 Jun: 60 of 117 fittable apps step (51%) vs 55% on all flows for the same apps and 54% for all flows thinned to the
  panel's size (10 seeds); lost F1 in steps 62% / 65% / 64%. All apps: 54% / 59% / 58%; 65% / 69% / 68%. Shuffled null 8-9% (p 0.003).
  Same week (+-1) for 53 of 55 apps stepping on both. Per-app window F1 drop panel vs all: r 0.96 (n 122), median 0.132 vs 0.135.
  App-client panel 42% vs thinned 41% (all flows 54%). Without the 1% heaviest codes (73% of flows): 44% vs thinned 48%, window
  drop r 0.95 vs light-client rows (n 120). Calendar weeks: 17 of 22 steps kept vs 38 of 42 elsewhere.
