# N33: page budget, body back inside 13 pages (night run, 15 Nov)

## Result
- **The body now ends on page 13, right column, at y=398 of 792.** The conclusion's last line is there; REFERENCES starts at y=423 on the same page. About 0.26 page is left: half a column, from y=398 to the column bottom at about 717.
- Before (the N13 build): the body ended on page 14, left column, at y=642. That was about 0.45 page over the limit.
- Build: `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/build_fulldraft_n33.py`. It is N13's `build_fulldraft.py` with the output set to `fulldraft_n33/`.
  - PDF: `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/fulldraft_n33/main.pdf`, 23 pages.
  - LaTeX errors: 0. Undefined references or citations: 0. Overfull hboxes: the 4 that N13 already had, and no new ones.
  - Measured with `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/n33_measure.py` (pdftotext -bbox).
- Section start pages:

| Section | Page |
|---|---|
| 6 | p7 |
| 7 | p9 |
| 8 | p12 L |
| 9 | p12 R |
| 10 | p13 R |

- Appendices: A measurement, B robustness, C cases, D never changed, **E detector (new)**, F application mix, G lab cost, **H server-address labels (new)**, **I retraining details (new)**.
- The red `\missing` text in Sec. 7 (S7-5, S7-12) still takes about 5 lines of the body. Resolving it adds margin.
- Approved Secs. 1-5, paper/, 09_related.tex and 12 are unchanged.
- Every number survives. The only number token that left the moved files is one duplicate "88" (S10-2, below).
- `\missing` and `\needcite` counts are unchanged (06: 1, 07: 2).
- Review page rebuilt (`build_workbench.py`), not published.

## Rounds
1. **S6-6 cut, S10-2 cut, S8-1 merged, S8-4 moved, S6-5 footnote moved, detector paragraphs and figure moved.** Body ended on p13 L, y=542 (0.63 page margin, too much).
2. **Detector figure back in the body.** Body ended on p13 R, y=503 (0.17 page).
3. **S7-11b shortened, S6-3 sentences merged.** Body ended on p13 R, y=453.
4. **S7-13 footnote moved.** Body ends on p13 R, y=398 (0.26 page). This is the final state.

## Cuts and moves (every change; old text kept in archive/results/reports/workbench/drafts/*.night_N33.tex)

| Block | What changed | Moved text is now in |
|---|---|---|
| S6-6 | Cut (author flag "merge with S7-11?"; N4 recommends dropping it). Both of its sentences were already stated elsewhere. | First sentence (labels must come from recordings): S7-1. Second (recording less often than weekly costs more): S7-11. Block text: `archive/results/reports/workbench/drafts/06_adaptation.removed_blocks.tex` |
| S6-5 | Footnote with the LAME, SAR and SHOT numbers moved; the claim sentence is unchanged apart from an appendix pointer | 11_appendix.tex **A-N-2** (new paragraph in app:neverchanged, after the table) |
| S6-3 | Two UniAlign sentences merged ("UniAlign, the only one of the three with a matched control, falls below ..."). Same content. | n/a |
| S7-8a + S7-8c + S7-8b | Merged into one body paragraph (S7-8a; author flag on S7-8b). It keeps every claim in short form: flags above chance, first flag in the step week, the trigger on CESNET-QUICEXT-25 close to weekly recording at about a sixth of the labels and above fixed or random weeks, never firing on CESNET-TLS-Year22, steering never beating the equal split. The head (last layer, five flows per application) is still named. | Full former texts: 11_appendix.tex **A-D-1** (= S7-8a, new opener), **A-D-2** (= S7-8c), **A-D-3** (= S7-8b: moved labels come from unchanged applications, whole budget to step applications, entropy detector) in the new section **app:detector** |
| S7-F3 (fig_detector) | Stays in the body. Moving it overshot the target by about 0.4 page. | n/a |
| S7-2 | Pointer `sec:ablations` -> `sec:detector`, because the steering result moved there | n/a |
| S7-11 | One sentence added from S8-1 (no check tests whether lab-generated flows look like users' flows, which needs same-network, same-period captures) | n/a |
| S7-11b | Shortened from 8 to 6 lines | Device time at five flows (a quarter hour per session, under two device-days a week) and "the emulation runs out of single-client sessions ..." are now in 11_appendix.tex **A-L-1** (app:labcost) |
| S7-13 | Footnote numbers (59% of flows, precision 0.98, 147 of 180 applications, 19% vs 8%, 63% vs 88%, /24 12-25%) moved; the body ends with an appendix pointer | 11_appendix.tex **A-W-1** in the new section **app:weaklabels** |
| S7.H2 | Header note only (steering is no longer in the ablations) | n/a |
| S8-0 | Opener now points to Sec. 7.3 for the limits of the emulated lab | n/a |
| S8-1 | Merged into S7-11 (author flag). Its untested point is S7-11's last sentence. The rest repeated S7-11 and S7-11b. | Block text: `archive/results/reports/workbench/drafts/08_limitations.removed_blocks.tex` |
| S8-4 | Moved, not cut, because N3 asked to keep the content. Text unchanged, with an appendix opener. | 11_appendix.tex **A-T-1** in the new section **app:retraining**. S8-5 now ends "... and Appendix I the comparisons and runs that are incomplete." |
| S10-2 | Removed. It is the alternative to S10-2b; N3 and N6 recommend S10-2b, which is S10-2 plus the detector clause. Both had been compiled into the N13 full draft. | `archive/results/reports/workbench/drafts/10_conclusion.removed_blocks.tex` |

## For the author
- Detector: the body keeps one paragraph and the figure, and the detail is in Appendix E. If page 13 gets tight again, moving fig_detector to Appendix E saves about 0.4 page more. In round 1 that change put the body end at p13 L, y=542.
- New appendix sections E, H and I. Appendix order (F application mix before G lab cost) does not follow the order in which Sec. 7 cites them (G in 7.3, F in 7.4). Swapping them is an option.
- S8-4 now lives in Appendix I. If you prefer to keep it in Limitations, it costs about 6 lines; the margin allows it.
- S10-2 vs S10-2b: only S10-2b remains in the draft. Restore S10-2 from the archive if you choose it.
