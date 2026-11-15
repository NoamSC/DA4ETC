# V3: approved Sec. 6 edits (N34, S6E) applied to paper/

- Edited: `paper/sections/F - experimental_results.tex` (only Sec. 6, l.1-120 before; everything from
  "\subsection{When Global Adaptation Helps}" on is byte-identical).
- Pre-edit copy: `archive/paper/sections/F - experimental_results.2026-11-15_before_S6E.tex` (logged in archive/MOVES.tsv).
- Figure for S6E-20: `figs/anatomy/paper/fig_maintenance.png` copied to `paper/figs/fig_maintenance.png`. The old
  `paper/figs/fig_maintenance_p2_family.png` is now unreferenced and was left in place (not moved).
- Applied with exact, whitespace-insensitive matching. Every Current, approved or not, matched exactly once in the pre-edit file.
- Scripts: `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/s6e/{items,apply,verify}.py`.

## 1. Items

| Item | Status | Evidence |
|---|---|---|
| S6E-1 | applied | New heading + `sec:adaptation` occur 1x. Old `\subsection{...}`, `sec:res_maint`, and the old `\section{Experimental Results}` + `\label{sec:results}` are gone (0x). |
| S6E-2 | applied | Proposed 1x, Current 0x |
| S6E-3 | applied | Proposed 1x, Current 0x |
| S6E-4 | declined, not applied | Current still 1x ("Each strategy is scored ... that week.") |
| S6E-4b | awaiting author, not applied | Same Current, still 1x |
| S6E-5 | applied | Proposed 1x, Current 0x |
| S6E-6 | applied | Proposed 1x, Current 0x (sorted-batch footnote gone) |
| S6E-7 | declined, not applied | Current still 1x (DANN week-10 footnote kept) |
| S6E-8 | applied | Proposed 1x, Current 0x |
| S6E-9 | applied | Proposed 1x, Current 0x |
| S6E-10 | applied | Proposed 1x, Current 0x |
| S6E-11 | applied | Proposed 1x, Current 0x |
| S6E-12 | applied | Proposed 1x, Current 0x |
| S6E-13 | inserted | 1x, right after the anchor "...can fall outside it.", which ends the S6E-12 Current. It therefore follows the S6E-12 Proposed text. |
| S6E-14 | applied | Proposed 1x, Current 0x (MFWDD sentence gone) |
| S6E-15 | inserted | 1x, as a new paragraph after l.48 (the end of S6E-14) |
| S6E-16 | inserted | 1x, directly after S6E-15 in the same paragraph |
| S6E-17 | deleted | Current 0x (FS-Net/MEDIC paragraph) |
| S6E-18 | deleted | Current 0x (Table tab:maint) |
| S6E-19 | deleted | Current 0x (Takeaway box) |
| S6E-20 | applied | Proposed 1x, Current 0x (figure*, fig_maintenance.png) |
| F-17 quoting | 0 needed | The V2 app-name scanner (`ef/quote.py`, 180 TLS + 50 QUIC class names) finds 0 unquoted names in the whole file. "Google services" is not a class name. |

**Word-level diff (before vs after):** 39 changed spans. Every changed word lies inside an approved Current span (before) or an
approved Proposed span (after). All 18 approved items and the old-heading removal are touched. **0 unapproved changes.**
Side effect: the replaced passages are now single long source lines.

## 2. Open references (not changed; need the author)

- **tab:maint** (table removed by S6E-18), 5 refs remain:
  - F l.70 (ablations), l.96 (tab:ablation caption), l.179 (second task);
  - main.tex l.239 (old MEDIC footnote);
  - also a main.tex l.19 comment.
- **sec:res_maint** (dropped by S6E-1): main.tex l.237.
- **sec:results** (old `\section` label removed with S6E-1), 6 refs: C - background l.24; 03 - data l.55; D - MEDIC l.10 and l.245;
  B - introduction l.24 and l.32. Per N34 this label belongs to the MEDIC results (drafts/07_medic.tex), so it resolves again
  when Sec. 7 is merged.
- **app:neverchanged** (S6E-15): defined only in drafts/11_appendix.tex, so it is undefined until the appendix is merged.
- **\needcite** (S6E-16, F l.17): the LAME/SAR/SHOT sentence. `\needcite` is not defined in main.tex, and the three bib entries
  (boudiaf2022lame, niu2023sar, liang2020shot) are missing.
- **Dangling "this rule"** (S6E-14, F l.14, "where every method meets this rule"): the rule was defined in S6E-4, which was
  declined, and S6E-4b is still pending. Until one of them is accepted, "this rule" has no antecedent.

## 3. Compile

The build used a copy of paper/ in `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/s6e_build/{before,after}` with the build_overleaf TinyTeX (pdflatex, bibtex, pdflatex x2).

| | before | after |
|---|---|---|
| Pages | 19 | 19 |
| LaTeX errors | 0 | 1: `! Undefined control sequence` (\needcite, F l.17) |
| Undefined cites | 0 | 0 |
| Undefined refs | app:cases, app:measurement (6), app:robustness, fig:fingerprint (3), sec:anatomy | same, **plus new:** sec:results (6), tab:maint (5), sec:res_maint (1), app:neverchanged (1) |

The `sec:detection` ref was removed by S6E-2. No ref that resolved before now fails, other than the four labels listed above.

## 4. Review page

`build_workbench.py` ran without error and wrote `results/reports/workbench/index.html`. It was not published. Its Sec. 6 slot
reads `drafts/06_adaptation.tex`, not paper/.
