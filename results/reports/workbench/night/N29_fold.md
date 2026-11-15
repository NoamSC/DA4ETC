# N29: tonight's validated results folded into the unapproved drafts (06, 07, 08, 11)

Archived first: archive/results/reports/workbench/drafts/{06_adaptation,07_medic,08_limitations,11_appendix}.night_N29.tex.
None of these files has an approved block. paper/, 09 and 10 are unchanged. Review page rebuilt with build_workbench.py and not published.
Every changed block carries "| night N29: ..." in its % PARA header.

## Per block
- **S6-5** (A5e, N25): added one sentence plus a footnote. LAME and SAR still lower never-changed apps below static on both datasets.
  SHOT (CESNET-QUICEXT-25 only) falls far below its matched control. None of the three scores above static.
  - Citations are `\needcite{}`: LAME (Boudiaf et al., CVPR 2022), SAR (Niu et al., ICLR 2023), SHOT (Liang et al., ICML 2020).
    Proposed keys boudiaf2022lame / niu2023sar / liang2020shot must be added to new_refs.bib.
  - Not used: N25's "LAME harms least of all methods". It is false on CESNET-QUICEXT-25 (self-training -0.002 and UniAlign 0.000
    beat LAME's -0.020).
  - The "CIs below zero" claim for SAR uses N25's report. A5e gives CIs only for LAME (both datasets), not for SAR.
  - **Figure option (author):** add the three methods to fig_maintenance / fig_adaptation / tab:neverchanged and change "eight
    methods" to "eleven" in S6-1 and S6-F1. S6-5's QUIC count would then read "eight of the eleven". TLS covers weeks 41-52 only.
- **S7-2** (R7): cut "since a lab captures an application from a few devices rather than from all of its users". It holds for 74% of
  sessions at five flows and under 1% at the 88% budget.
- **S7-6** (R7, R1): the 88% budget is now described as "most of each application's weekly flows in our sample labeled" and called
  an upper bound (pointer to sec:realism). The five-flow fine-tune result ("about half") was added. The paragraph reads correctly
  under either headline.
- **S7-11** (R8): added the client-disjoint result. At five flows with fine-tuning, the gap closed drops by about a tenth
  (49.8% vs 54.8%). The placebo locates the drop on client overlap. Numbers are in a footnote.
- **S7-11b, new** (R7, R8): what each budget asks of a lab.
  - Five flows per app is a short single-client session, under two device-days a week in total.
  - The largest budgets widen sessions to hundreds of clients per app. Client-disjoint scoring there is unchanged, but only 5.8% of
    rows qualify.
  - The block ends with "the largest budgets bound how much lab labels can recover rather than describe a lab protocol".
- **S7-13** (R9, N19): filled the placeholder.
  - Message: precise but partial labels that lose applications over the year, go missing at steps more than twice as often as in
    other weeks, and close far less of the gap than MEDIC at matched labels (63% vs 88%). CESNET-TLS-Year22 predates ECH, so this
    is an upper bound.
  - Left out:
    - R9's "33% of server-class steps": it uses the older a2_taxonomy class 'server' (27 apps), not the paper's server-move class.
    - The SNI-label control (/24 0.729 at the largest budget).
    - The 889/wk numbers (45% vs 54%): they are not in R9.
- **S8-1** (R7, R8): "scoring the lab's own clients" added to the bounded checks. New sentence: at the largest budgets, sessions
  draw on most clients of each application's server network.
- **S8-6, new** (A3d, N26): the models are fragile to a few dozen server bytes across almost every app, but fragility does not
  predict later steps (AUC 0.56 / 0.47). Untested: whether other features would lose less. Numbers are in a footnote.
- **App. robustness** (11_appendix):
  - Two rows added to tab:robustness:
    - Fixed clients (A1p): 117 = the apps the panel can fit, of 122 degraded; there is no CI.
    - Without the six week-50 steps (A9c, mech variant): 116 / 62 / 53% [38, 66] / 64% [49, 75] / 9% / 48-62%. **116/62, the
      lost-F1 CI and the 9% come from N27's table and are not yet in A9c.**
  - New paragraphs:
    - A-R-2: fixed clients (A1p).
    - A-R-3: ramp null and weights (A1r). It supersedes the A1 "14.5% / 8.6%" note.
    - A-R-4: no reversion (A1r).
    - A-R-5: the week-50 collection change (A9c). It says "no other step week of either dataset coincides with a collection change",
      which comes from N22's report; A9c does not state it.
- **App. lab cost, new** (A-L.H, A-L-1, A-L-T1 tab:labcost, label app:labcost; R7).
  - Columns: labels/wk, pool share, one client/one day, clients per session, device-hours, bank.
  - Dropped N24's macro-F1 column: fig_repair carries it, it mixed heads, and the 25 x 1 fine-tune value (0.804) is not in R1.
  - The one-client/one-day shares use R7's 0.8% / 0.9% (N24's draft table rounded them to 1%).

## Needs the author's decision
1. **MEDIC headline:**
   - (a) Keep 88%, stated as an upper bound of lab labels. This is what the drafts now say.
   - (b) Lead with the lab-realistic five-flow budget (about half the gap; 50% client-disjoint) and make 88% the end of the curve.
   - Under (b), S7-3 ("MEDIC trains from scratch") and S7-6 need reordering, and the abstract changes.
2. **fig_medic box** (p10_report_figs.py medic(), not edited): change 'every app,\na few flows each' to 'every app,\nin sessions'.
   **fig_repair legend:** change "4 sessions per app" to "up to 4 sessions per app".
3. **Evasion clause** (A3d), proposed for S8-6 or the ethics appendix, not added: "The same fragility means that padding, such as TLS
   record padding or QUIC PADDING frames, can degrade these models on purpose."
4. **Week 50:** if the six steps are excluded from the headline, the TLS anatomy changes (A9c):
   - A-R-5 moves to app:measurement (N27's appA-dec text).
   - The new table row becomes the headline row.
   - 56 -> 53% and 66 -> 64%.
   - "At least half across cutoffs" fails (48%).
5. **Weak labels:**
   - Keep S7-13 as an ablation, or add a weak-IP line to fig_repair?
   - Soften S7-1 / Background "labels come only from recording known applications" to "labels for every application"? The text is
     unchanged.
6. **Lab-cost table:** appendix (now) or Sec. 7 realism (N24's S7-T2)?

## For the orchestrator
- Add the bib entries for LAME / SAR / SHOT (Crossref or DBLP).
- Add to A9c: 116/62, the lost-F1 CI [49, 75] and shuffled 9% (from p25_w50_anatomy.json).
- R9 vs R7 naming is fine in NUMBERS. N19's report still calls its block "R7", and its "server class" means a2_taxonomy's.
