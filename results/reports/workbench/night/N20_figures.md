# N20: figure audit and polish (15 Nov)

Scope: every figure in `paper/sections/*.tex` (04, 05, B) and `results/reports/workbench/drafts/*.tex` (= `results/reports/workbench/figs_used.json`)
plus the two unused Sec. 5 Google figures. Drawn by `scripts/anatomy/p10_report_figs.py` unless noted. Old NDSS sections D and F and
`paper/main.tex` still include `paper/figs/` legacy PNGs (system_design, fig_repair_boundary, fig_kchoice_*, fig_wf_maintenance_v3,
fig_repair_head_bakeoff, fig_feature_fingerprint, ...). The drafts 06/07/11 replace them, so they were not audited.

Before redrawing, each PNG was copied to `archive/figs/anatomy/paper/<name>.2026-11-15_before_N20_polish.png` and logged in archive/MOVES.tsv.
paper/ was not touched. **Upload to Overleaf `figs/`:** fig_jumps, fig_examples, fig_stepmap, fig_decomp, fig_causes (redrawn; paper/figs copies are stale).
A shared x-axis title constant `XW` was added in p10: 'week (2022)' / 'week (2024-2025)' for panels whose ticks show months only.

| figure (block) | problems found | change | caption |
|---|---|---|---|
| fig_jumps (Fig. 1, p4) | titles "(trained on week 16)" / "(trained on 2024-W41)"; y "F1 of the frozen model"; no x-axis title | titles = dataset names; y "weekly F1"; x "week" on both panels. Apps, data and the gated-step assert are unchanged (p4 re-run: same 8 apps, same fits) | approved caption still matches, no change |
| fig_examples (S4-F1) | no x-axis titles | x "week (2022)" / "week (2024-2025)" on each panel; height 4.0 -> 4.4 in | no change |
| fig_stepmap (S4-F2) | no x-axis titles; "68 step apps" / "54 other" counts sit on the heatmap rows (annotation, not a legend; left as is) | x "week (2022)" / "week (2024-2025)" | no change |
| fig_decomp (S4-F3) | no x-axis titles | x "week" (ticks carry the year) | no change |
| fig_causes (S5-F1) | legend clipped at both edges ("client / server move", collateral patch) | legend handles and spacing tightened, now fully inside the 3.33 in width. Bar labels "23%" and "15%" touch in the CESNET-QUICEXT-25 row (left as is) | no change |
| fig_feb17_hourly (S5-F3, p8) | Google full = blue here but orange in fig_google_weekly | none here (block approved "keep as is"); **fig_google_weekly recolored to match** | no change |
| fig_cases (S5-F4) | report only. Bottom-row titles and legend at 8 pt (FS-1), below the 9 pt rule; top-right panel has no y title (shared axis, labels hidden) | none (author's design) | none |
| fig_maintenance (S6-F1) | **titles show training week**; no x-axis titles | titles = dataset names; x "week (2022)" / "week (2024-2025)"; height 3.2 -> 3.4 in | no change |
| fig_medic (S7-F1) | report only. Box sub-text at 6-7 pt (FS-2, FS-3), below 9 pt; box "Correct mix" might be "Correct application mix" (caption says "application mix") | none (author's design) | none |
| fig_repair (S7-F2) | none blocking (shared y axis; legend above) | none (PNG byte-identical; archive copy is redundant) | none |
| fig_detector (S7-F3) | left panel had no title; titles centered while all other figures are left-aligned; QUIC panel had no y title and its two reference lines had no labels; "no update" was gray dashed here but black dashed in fig_repair; legend names differ from caption ("top signal weeks", "top step weeks", "confidence", "share") | left title "Both datasets"; titles left; y title on QUIC panel; "every week" / "no update" labels on QUIC panel; no update = black dashed; legend: "confidence drop", "share change", "largest confidence drop*", "most steps*" (caption terms) | no change needed (caption already uses these terms) |
| fig_week10 (A-M-F1) | legend clipped at both edges; x title carried the training week "(model trained on week 1)" | legend inside the free space right of the drop; x "week of 2022" | **must change** (training week left the axis; legend terms): see below |
| fig_june22 (A-M-F2) | no x title; "22 Jun" label over the blue line; "training week" text crossed by the 13 May line | date labels above the data (y-axis to 40, ticks to 35); "training week" moved to free space with a leader line; x "day (2022)" | no change |
| fig_adaptation (A-N-F1) | dataset headers drawn over the data (CESNET-QUICEXT-25 header on the AdaBN interval); "Self-train." abbreviation | headers on their own rows; "Self-training" | no change |
| fig_prior (A-P-F1) | "900/wk" shorthand in row labels | "900 labels/week" etc. | no change |
| fig_google_weekly (unused; S5-F2 pulled) | Google full orange / resumed blue / Cloudflare green, opposite to fig_feb17_hourly; legend over the post-step line | colors as fig_feb17_hourly (Google full blue solid, Google resumed green dashed, Cloudflare full orange dotted), labels as there; legend below; x "week (2024-2025)" | if reinstated, no color words in caption |
| fig_google_restore, fig_google_input (unused) | not in any draft; not redrawn | none | none |

Proposed A-M-F1 caption (fig_week10):
"Change in macro-F1 of a static model trained on the first week of 2022, relative to its training week: observed, with feature drift only, and with label-distribution drift only. Dotted line: week~10."

## Consistency left for the author
- Reference lines differ between figures: weekly retraining with every flow labeled = gray dashed in fig_maintenance, black solid in fig_repair; DANN = brown line in fig_maintenance, gray dotted in fig_repair. Harmonizing needs a choice of one style per line.
- fig_detector: the trigger star is orange in the TLS panel, and orange means CESNET-QUICEXT-25 in the left panel of the same figure.
- Below 9 pt: fig_cases (8 pt), fig_medic (6-7 pt), fig_google_weekly / fig_google_restore legends (8 pt).

## Files changed
- scripts/anatomy/p10_report_figs.py (examples, stepmap, decomp, causes, maintenance, detector, week10, june22, adaptation, prior, google_weekly)
- scripts/anatomy/p4_fig_jumps.py (titles, y/x titles; p4_fig_jumps.json rewritten with identical values)
- figs/anatomy/paper/: fig_jumps, fig_examples, fig_stepmap, fig_decomp, fig_causes, fig_maintenance, fig_detector, fig_week10, fig_june22, fig_adaptation, fig_prior, fig_google_weekly (.png)
