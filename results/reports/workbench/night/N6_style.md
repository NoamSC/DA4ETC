# N6: style and fact-check pass on 08_limitations, 10_conclusion, 11_appendix (night, 15 Nov)

Backups: archive/results/reports/workbench/drafts/{08_limitations,10_conclusion,11_appendix}.night_N6.tex. No block in these
files was approved, so all edits are in place; each changed block's `% PARA` header ends with `| night N6: ...`.
Workbench rebuilt (renders; not published).

## Sec. 8 (08_limitations.tex)
- S8-0: opener now covers the new S8-5 ("how we trained and selected the models").
- S8-1: dropped the repeat of S7-11's opening (real users, same servers and versions); pointer `sec:results` -> `sec:realism`.
  **The orchestrator must add `\label{sec:realism}` under `\subsection{Realism of the Emulated Lab}` (07_medic.tex S7.H3).**
- S8-2 (N3 HIGH): removed the dangling pointer to a MAWI check in Sec. 5 (S5-9 removed); used N3 option (b): "An unlabeled
  backbone trace from another country ... neither confirms nor refutes the per-application anatomy." "Each protocol ... one
  backbone" -> "Both datasets come from one national backbone." Same dangling pointer is in paper Sec. 3 (approved; N1/Overleaf).
- S8-3: "two documented measurement changes that affect the model" (A9 also has the 18 Jan link change).
- S8-4 (N3 HIGH): instability only "with every pool flow labeled ... one or two epochs after the checkpoint" (K=5-100 runs have no
  non-finite steps); added "and not at all for the configuration of Sec. results"; cut flag dropped (Sec. 7 trains from scratch).
- S8-5 (NEW, proposed): "Choice of MEDIC's configuration": from-scratch training and sessions per application were chosen on the
  scored weeks without validation weeks, so the score may be optimistic; Fig. repair shows every configuration we ran.

## Sec. 10 (10_conclusion.tex)
- S10-1 (N3 MED): causal "shared infrastructure puts the steps ... in the same week" -> "Applications on the same server network
  often have their steps in the same week" (matches Sec. 5's "coarse proxy").
- S10-2 and S10-2b: 88% scoped "on CESNET-TLS-Year22" (QUIC has no gap measure). S10-2b: "toward flagged" -> "toward changed
  applications" (R6: hindsight steering does not help either).
- **Recommend S10-2b**: Sec. 7 now has a detector subsection led by the QUIC trigger; S10-2 would leave it out of the conclusion.

## Appendix (11_appendix.tex)
- A-M-2 (MED): links lacked histograms only from 18 Jan (one) and two later undated points (two), not "until 22 June" all year.
- A-M-F2 caption: "the 62 applications whose share jumps on 22 June".
- A-R-1 (MED): QUIC first-run clause now stated in place and points to sec:limitations (Sec. 3 says nothing about it).
- A-R-T1: 11.1% -> 11%; caption "cluster-bootstrap" CIs; final CESNET-QUICEXT-25 row cutoff sweep `--` -> 81--88% (N9, from p1).
  The table is hand-written in the draft (figs/anatomy/paper/tab_robustness.tex is p9's generic table and lacks these rows).
  Open: "exposure below 0.10" Step count still `--` (A9 implies 30 = 57% of 53; fill only once confirmed from a11/p1).
- A-C-1: dataset named once (all cases are CESNET-TLS-Year22); "every claim" -> "the claims". A-C-T1: Protocol column dropped.
- A-C-3 (HIGH): adobe-updater opens with the exact 82-B growth of the server's last first-flight packet on 24 Aug ~19 UTC, on
  both server networks; recall by size (0.98 vs 0.29) in a footnote; "lose most of it".
- A-C-4: added "the 97 client addresses seen in both windows fall from recall 0.99 to 0.00" (A7b).
- A-C-6: "nearly all of them outlook flows" (1,298 of 1,314); cut flag dropped (only collateral case; Sec. 5 names it).
- A-C-7 (HIGH x2): eset-edtd's recall falls in the 22 June switch hour, and rebuilt histograms restore it (0.09 -> 0.77 vs 0.78,
  footnote), so the step is the artifact; opera-weather is a request change on 21 June under the old measurement, not restored by
  rebuilt histograms, an application change not counted only for too few weeks; "exposure 0.51" dropped.
- A-N-1: kan2021investigating added for DroidEvolver++. A-N-T1: $-0.000$ -> $0.000$.
- A-P.H: "Estimating the Class Mix" -> "Estimating the Application Mix" (label `app:classmix` kept).
- QUIC case reruns (N9: google-calendar, google-ads now collateral, google-pay, openx not degraded): no QUIC case text or row in
  this appendix, so nothing to change; openx was already out.

## Decisions for the author
1. eset-edtd and opera-weather (A-C-7 + two table rows): Sec. 5 no longer mentions either. Proposal: keep eset-edtd, but move it
   to the measurement appendix as one sentence after A-M-3 (it is the direct test that justifies removing the artifact's steps:
   rebuilt histograms restore its recall), and cut opera-weather (not counted by the week rule, adds no evidence for any claim;
   then also drop "and Opera" from the release-notes sentence of A-C-1). Kept both in place for now, with N3's fixes.
2. S10-2 vs S10-2b: recommend S10-2b.
3. S8-5 (new) and S8-1's new pointer `sec:realism` (label must be added in Sec. 7).
4. N3 observation, not in the text: eset-edtd's weekly F1 collapses in week 18 (0.04) and recovers in week 19, possibly the
   13 May export change inside the test window; S8-3's "undated change" sentence covers it only implicitly.
