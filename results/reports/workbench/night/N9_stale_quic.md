# N9: CESNET-QUICEXT-25 numbers still on a non-final model (15 Nov night run)

Paper QUIC model = `quic_data.SRC_RUN = 'source_final'`. I checked every QUIC figure, table and number in paper/sections/*.tex,
drafts/*.tex and tabp_paper_tables.tex back to its script, then to the model it loads (code, output time vs
infer_source_final 14 Nov 07:29, `source_final` in b1_quic_anatomy.json by 11:43, and the values against NUMBERS QS2).

## Stale items

- **S1. fig_jumps.png (Fig. 1, intro, `fig:jumps`; paper/sections/B - introduction.tex l.42-47) shows openx, and openx has no step on the final model.**
  The figure was redrawn on source_final (p4_fig_jumps.json 14 Nov 21:50, all-app macro-F1 0.886 at 2024-W41), but its
  hand-picked app list `QUIC_APPS` (scripts/anatomy/p4_fig_jumps.py l.36) was chosen on the old model. On source_final, openx's
  step fit goes from 0.875 to 0.825 (drop 0.089, below 0.15, so not degraded, and a loss under 0.10, so not a step by the paper rule).
  p4 sets `step: True` from BIC alone. The caption "Each application loses F1 in a single step in its own week" is therefore false
  for one of the four QUIC lines.
  Old (A4, source_2024-W41): openx 2025-W07, 0.68 -> 0.37, drop 0.34. New: p4_fig_jumps.json QUIC.apps.openx and the
  results/anatomy/cases/quic_openx.json created tonight (step fit at 2025-W09, gated/paper step false).
  **Fix:** in p4 `QUIC_APPS`, swap openx for a step app in a week not already on the panel. Options (b1_quic_anatomy.json fits,
  p2 class): usercentrics 2025-W20, 0.79 -> 0.45 (collateral), or uber 2025-W14, 0.62 -> 0.26 (client update or server move).
  Then rerun p4 (CPU) and copy the result to paper/figs/fig_jumps.png. The caption can stay as it is. **Author decision:** which app.

- **S2. QUIC case-study evidence (results/anatomy/cases/quic_{google-ads,google-calendar,google-pay,openx}.json, 5 Nov) was built on source_2024-W41.**
  **Done:** the old files were copied to archive/results/anatomy/cases/quic_<app>.2026-11-15_old_model_source_2024-W41.json, and
  the old figures to archive/figs/anatomy/cases/ (both logged in archive/MOVES.tsv). I reran
  `c1_case_evidence.py --dataset quic` on source_final (SLURM cpu-killable jobs 1203511-1203515, all rc 0). New files:
  results/anatomy/cases/quic_<app>.json, plus quic_openx_t2025-W07.json for a like-for-like comparison, and
  figs/anatomy/cases/quic_<app>.png.
  Old vs new (step fit F1 pre -> post; 3-week window recall; class):

  | app (t) | step fit F1 | recall, full handshakes | recall, resumed | A2 class (precision share) | false positives post (top source) | daily recall 16/17/18 Feb |
  |---|---|---|---|---|---|---|
  | google-calendar (W08) | 0.87->0.32 -> **0.92->0.04** | 0.85->0.21 -> **0.90->0.03** | 0.20->0.19 -> **0.46->0.46** | server (0.20) -> server (**0.41**) | 14,429 (usercontent 10,993) -> **24,263 (23,652)** | 0.86/0.38/0.19 -> **0.90/0.27/0.02** |
  | google-ads (W08) | 0.84->0.46 -> **0.94->0.49** | 0.94->0.42 -> **0.98->0.60** | 0.69->0.75 -> **0.91->0.92** | server (0.46) -> **collateral (0.64)** | 89,199 (youtube 29,619) -> **128,917 (youtube 38,221; google-calendar 15,908)** | 0.92/0.60/0.49 -> **0.98/0.75/0.67** |
  | google-pay (W51) | 0.50->0.01 -> **0.86->0.53** | 0.00->0.00 -> **0.64->0.34** | 0.45->0.03 -> **0.78->0.39** | server -> server | 95 -> 37 | n/a |
  | openx | W07 0.68->0.37 -> **W09 0.88->0.83, not degraded** | 0.88->0.76 -> 0.98->0.97 | 0.59->0.48 -> 0.70->0.56 | collateral -> no step | 4,695 -> 459 | n/a |

  The model-free inputs (server bytes, input SMDs, matched pairs and their coverage, handshake shares) do not change.
  google-calendar now loses almost all of its recall, and the full-versus-resumed contrast is much sharper. google-ads now
  falls in the **collateral** class under the A2 rules, which agrees with p2 and tab_feb17.tex.
  **Proposed text fix:** none is needed in the drafts. The case appendix (11_appendix.tex, tab:cases) lists only TLS cases, and
  S5-8 uses the p8 recall split (0.98 -> 0.62 on changed hostnames vs 0.97 -> 0.95 on unchanged ones), which is already on
  source_final. If QUIC rows are added to tab:cases, use: `google-calendar & QUIC & 2025-W08 & 0.92 $\rightarrow$ 0.04 & same clients and servers`
  and `google-ads & QUIC & 2025-W08 & 0.94 $\rightarrow$ 0.49 & collateral`. Do not describe google-ads as a same-clients-and-servers case.

- **S3. Docs that still carry old-model QUIC case numbers (I did not edit them; the orchestrator should merge).**
  - NUMBERS A4 table (l.546-549): google-pay 0.50->0.01 becomes 0.86->0.53 (drop 0.41); google-hangouts 0.76->0.11 becomes 0.88->0.31
    (drop 0.85); openx 0.68->0.37 becomes "no step (drop 0.089)"; google-calendar 0.87->0.32 becomes 0.92->0.04 (drop 0.90). Source: p4_fig_jumps.json.
  - NUMBERS A7 l.767 "Paper-ready: QUIC google-calendar, google-ads (17 Feb), openx (collateral)" should become: google-calendar
    (same clients and servers), google-ads (collateral); drop openx. The STALE note at l.758-759 can now point to the rerun files.
  - docs/drift_case_studies/c_quic_google-calendar.md, c_quic_google-ads.md and README rows 9-11 should take the new values in S2
    (google-ads verdict becomes collateral; openx becomes "rejected: not degraded on the final model"). There is no c_quic_google-pay.md.
  - REPO_MAP l.34 says p13 reads infer_dann_srconly, but the code reads `infer_{SRC_RUN}` and the output is final. The text is stale; the result is not.

- **S4. Minor: the robustness table leaves the final QUIC model's cutoff sweep empty** (11_appendix.tex tab:robustness, row
  "CESNET-QUICEXT-25 & mm-CESNET-v2, 2024-W41": "--"). The value exists: p1_side_by_side.json QUIC.gated.step_fraction_thr_range
  = [0.806, 0.880]. **Fix:** replace that row's last "--" with `81--88\%`. The "first run" row's 77--84% matches
  p9 QUIC-W41-first (0.767-0.842) and is correct.

## Old-model outputs that the paper does not use (no fix needed)
- b1_w08_{diag,attrib,collateral,fp_decode,fp_split,psk}.json (27-28 Oct) hardcode infer_source_2024-W41. No paper number
  comes from them; the 17 Feb numbers come from p3, p8, p13 and p18, all on source_final.
- quic/repair/anchors.json (30 Oct; b1_anchor.py l.42/55 hardcodes infer_source_2024-W41): its `static_*` fields are the old
  model's (0.481). The weekly-retrain anchors do not depend on the source model, so the S7-5 claim ("largest budgets exceed weekly
  retraining") still holds. If the file is ever rerun, b1_anchor.py should use Q.SRC_RUN first.
- fig_quic_jumps.png and fig_tls_jumps.png (2 Nov) are old and included nowhere. b1_rare_apps and b1_source_checks are not cited.
- scratch_K1000000_S1_seed0_lr1e-3.json (2 Nov, static_fq_same_rows 0.481) feeds fig_repair. It is source-independent (random
  init; the pool's inputs and labels are unchanged since 28 Oct, and only the embeddings were rebuilt), so 0.817 stays valid. Seeds 1-2
  are running in another task (jobs 1203286/7).

## Checked and already on source_final
TabAnatomy, TabCauses and TabFeb (p12, 14 Nov 21:55; they match QS2). fig_examples, fig_stepmap, fig_decomp (p11), fig_causes (p2),
fig_maintenance (p14), fig_adaptation (p15), fig_repair (refit _v2, ft 14 Nov), fig_prior (p7), fig_detector (p16 +
schedules_summary, 14 Nov 20:19), fig_google_weekly (p13), fig_google_input and fig_google_restore (p18), fig_feb17_hourly
(model-free). All 14 label-free inference directories (oldest file 14 Nov 11:47 or later, logs `source_run: source_final`).
The QUIC numbers in the 04, 05, 06, 07, 08 and 11 drafts match QS2. paper/main.tex and sections D/F/G contain no QUIC numbers.
