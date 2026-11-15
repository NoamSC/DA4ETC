# N3 fact-check: Secs 8-10 and appendix drafts (night run, 15 Nov)

Scope: results/reports/workbench/drafts/08_limitations.tex, 09_related.tex, 10_conclusion.tex, 11_appendix.tex (read only),
checked against docs/NUMBERS.md (A1, A3c, A5, A5d, A6, A7/A7b/A7c, A8, A9, QS2, R1, R4, R5, D) and their result files, paper/sections
03-05 and 07_medic.tex. Severity: HIGH = wrong or contradicted by the evidence; MED = misleading, stale or dangling; LOW = style or precision.
Everything not listed was checked and matches (robustness table: all 8 rows vs p9_robustness.json + A1/A9/QS2; never-changed table vs
A5/QS2; A-M-1 vs A8; A-M-2 vs A9; A-P-1 vs R5 + p7_bbse_heldout.json; chrome-remotedesktop, xiaomi-tracking, nvidiagfe-services numbers
vs c_tls_*.md and p19 JSONs; S10 numbers; all 44 cite keys exist in paper/refs_downloaded.bib or drafts/new_refs.bib).

## Case-study appendix (A7b audits of 15 Nov)

- **HIGH** A-C-7 "opera-weather's daily recall falls to zero between 20 and 22 June, its exposure is 0.51 ... We count neither as an
  application change." Evidence: NUMBERS A7b: opera-weather is REJECTED as an artifact case: its client request changes on 21 June under
  the OLD measurement (new-request share 0.24 -> 0.86; recall 0.71 -> 0.18 -> 0.00 before the 22 June switch); rebuilt histograms do not
  restore it (0.02 -> 0.00, n 126); it is not counted only because it has 13 eligible weeks (< 15). The draft also contradicts its own
  table row ("request change (too few weeks)"). Fix (replace the opera-weather part and the last sentence of A-C-7):
  "opera-weather changes one day earlier, on 21 June, under the old measurement: most of its flows switch to a new request pattern and
  its recall falls to zero, and rebuilt histograms do not restore it. This is a change of the application, but it has too few weeks
  with enough flows for the step fit, so it does not enter our counts." Also update the PARA plan ("exposure 0.51" no longer the point).
- **HIGH** A-C-7 eset-edtd "daily recall falls over the days of the measurement artifact ... its exposure to the artifact is 1.00."
  Missing the decisive test (A7b): with server histograms rebuilt from the packet sequence, post-switch recall returns 0.086 -> 0.774
  (n 3,852) vs 0.783 before (n 3,941); the fall is in the 22 June 10-11 UTC switch hour. Fix: replace the first sentence with
  "eset-edtd's recall falls in the hour on 22 June when its links resumed exporting histograms." and append after "is 1.00":
  "Given histograms rebuilt from the packet sequence, as before the switch, the static model recovers its earlier recall, so we count
  this step as the measurement artifact." (Numbers can go in a footnote: 0.09 -> 0.77 vs 0.78 before.)
- **HIGH** A-C-3 adobe-updater does not lead with the 82-B change. Evidence: A7b + p19_case_tls_adobe-updater.json `server_flight`: on
  24 Aug 2022 at ~19 UTC the 4th packet (last packet of the server's first flight) grows by exactly 82 B in all five handshake patterns,
  on both AS16625 and AS20940; recall of sampled flows 0.98 with the old size (n 179) vs 0.29 with the new size (n 359); 99% of the
  loss is on unchanged JA3+ASN. The draft says only "The first three packets keep their sizes, but the flows end differently". Fix: new
  opening: "On 24 August 2022, around 19:00~UTC, the last packet of the server's first flight grows by exactly 82~B in every handshake
  pattern and on both of its server networks; before the change, flows with the old size keep their recall, and after it, flows with
  the new size lose most of it. The server name, the main server network (AS16625) and the clients stay the same: flows from client
  addresses seen in both windows fall from recall 0.85 to 0.23." Then keep the flow-end sentences ("The flows also end differently: ...")
  and the microsoft-weather sentence. Note: post-change flows without a recognized pattern also fail (recall 0.19, n 199), so say "lose
  most of it", not "all of it".
- **MED** A-C-6 "most of them outlook flows". Evidence: A7b 1,298 of 1,314 wrongly assigned flows = 98.8%. Fix: "nearly all of them
  outlook flows" (98.8% in a footnote if wanted).
- **MED** A-C-6 PARA flag "cut? ... openx already shows collateral loss": stale, openx was removed (A7b: built on the old QUIC model;
  not degraded on source_final). nvidiagfe-services is now the only collateral case and Sec. 5 (approved, in paper) names it. Fix:
  drop the cut flag; keep A-C-6.
- **LOW** A-C-4 xiaomi-tracking: correct as written ("to which it is not exposed"; A7b exposure before the move 0.000; A9's -0.21 is
  contaminated and is not used). Optional strengthening from A7b: "the same 97 clients go from recall 0.99 to 0.00" after "AS20940 ...
  from week~27".
- **LOW** A-C-1 / A-C-T1: every remaining case is CESNET-TLS-Year22, so "(on CESNET-TLS-Year22, a 10% sample ...)" and the Protocol
  column carry no information. Fix: "on the static model's predictions for a 10\% sample of the CESNET-TLS-Year22 test split"; drop the
  Protocol column. Also "re-derived every claim" -> "re-derived the claims" (A7: 3 of ~300 not checkable).

## Appendix: measurement changes and robustness

- **MED** A-M-2 "Until 22 June 2022, three peering links exported flows without packet histograms". Evidence: A9: export was disabled
  on one link on 18 January and on two at unknown dates between February and June; the three links lacked histograms only from those
  dates. Fix: "From 18 January (one link) and from two later, undated points (two links) until 22 June 2022, three peering links
  exported flows without packet histograms;". This also makes "Earlier changes ... at the earlier dotted lines" follow.
- **MED** A-R-1 "the first 2024-W41 model is the shorter-trained run that the final mm-CESNET-v2 continues (Sec.~\ref{sec:setting})":
  Sec. 3 (paper/sections/03 - data.tex) says nothing about the QUIC model's training; the only place is S8-3. Fix: point to
  Sec.~\ref{sec:limitations}, or state it here in one clause.
- **LOW** A-R-T1 Shuffled for the QUIC 2024-W41 row "11.1%" vs "11%" in every other row and in the Sec. 4 footnote. Fix: "11\%".
  Caption: "Brackets: 95\% cluster-bootstrap confidence intervals" (p9 `ci_cluster`; the app-bootstrap CIs differ).
- **LOW** A-R-T1 "exposure below 0.10" row, Step "--": the count is 30 (57% of 53; A9). Fill only if the orchestrator confirms from
  a11/p1 output.
- **LOW** A-M-F2 caption "the 62 applications on the three links": A9 defines them as the 62 apps whose 30-packet share jumps on
  22 June (a proxy for being on the links). Fix: "the 62 applications whose share jumps on 22 June".
- **MED** A-N-1 cites xu2019droidevolver for DroidEvolver++; DroidEvolver++ is proposed by Kan et al. (SUMMARIES: kan2021investigating
  "diagnoses design flaws, proposes DroidEvolver++"). Fix: add kan2021investigating to the cite group (and wherever DroidEvolver++ is
  named in Secs. 6-7; N2's scope).
- **LOW** A-N-T1 "$-0.000$" for QUIC UniAlign -> "$0.000$".
- **MED** A-P.H "\section{Estimating the Class Mix}" violates the "application mix" rule (STATUS 14 Nov: 'class mix' -> 'application
  mix'). Fix: "\section{Estimating the Application Mix}" (label app:classmix may stay).

## Sec. 8 (limitations)

- **HIGH** S8-2 "The MAWI traces from Japan \cite{cho2000mawi} check only the change at Google's servers (Sec.~\ref{sec:why})": Sec. 5
  as applied to paper/ has no MAWI check (S5-9, which held it, was removed: archive/.../05_why.removed_blocks.tex). Dangling pointer;
  same problem in Sec. 3 line 15 (approved text; N1). Fix: either restore the regional check as one appendix sentence (A3: MAWI
  samplepoint-F, Google-like full-handshake flight median change -10 B [-55, -5], no step by 21 Feb) and point there, or replace the
  sentence with "An unlabeled backbone trace from another country \cite{cho2000mawi} shows both gradual drift and routing steps in
  operator-level aggregates, so it neither confirms nor refutes the per-application anatomy." (and fix Sec. 3 accordingly).
- **HIGH** S8-4 "every weekly run became numerically unstable shortly after the checkpoint we report": true only at the largest budget.
  Evidence: results/anatomy/quic/repair/scratch_K1000000_S1_seed0_lr1e-3.json: 12/12 weeks non-finite 1-2 epochs after the best epoch
  (seed 2 run, in progress: same in W10); scratch_K{5,25,100}_S1_seed{0,1,2}_lr1e-3.json (15 Nov, used by the new Sec. 7 from-scratch
  curve): zero non-finite steps in every week. Fix: "On CESNET-QUICEXT-25, training from scratch used a lower learning rate than on
  CESNET-TLS-Year22, and with every pool flow labeled each weekly run became numerically unstable one or two epochs after the checkpoint
  we report." Keep S8-4 (do not cut): Sec. 7 now uses from-scratch training on both datasets, and the network-head BBSE comparison
  (p7_bbse_heldout_net.json: seed 0, K = 5/100/1000 only, clipped estimator) does not cover MEDIC's main configuration (four sessions per
  application, ~196k labels/wk); add "and not at all for the configuration of Sec.~\ref{sec:results}".
- **MED (cross-section, for N2/N12)** the QUIC from-scratch K=max point (QS2 R4 "0.817") is the 2 Nov run scored on the pre-rebuild pool
  rows: its `static_fq_same_rows` is 0.481, whereas every other QS2 R4 number uses the rebuilt pool (static 0.655). The new K=5-100
  scratch runs use the rebuilt rows (static 0.655) and score 0.46-0.54, i.e. below the static model. Any Sec. 7/10 statement that puts
  QUIC from-scratch K=max next to static 0.655 or fine-tune 0.847 compares different rows until the seed-1/2 reruns land.
- **MED** S8 misses the selection caveat already flagged in STATUS (14 Nov 22:33): MEDIC's reported configuration (from scratch, four
  sessions per application on CESNET-TLS-Year22) was chosen on the same final-quarter weeks it is scored on. Fix: add to S8-4: "We chose
  MEDIC's configuration on the weeks we report, without separate validation weeks."
- **LOW** S8 does not mention the adaptation controls that are missing (A5d: TLS Proteus same-steps control and TLS DANN lambda-0 at
  week 16 not run; UniAlign and DANN start from scratch). If Sec. 6 states them, nothing needed; otherwise one clause in S8-4.
- **MED** S8-1 "The checks of Sec.~\ref{sec:results}": the realism checks are in the unlabeled subsection "Realism of the Emulated Lab"
  after sec:detector, not in sec:results. Fix: add \label{sec:realism} there and cite it. S8-1 also repeats S7-11's opening almost
  verbatim ("lab clients are real users of the same network ... servers, application versions"); keep it in one place (S8-1 flag stands).
- **LOW** S8-3 "two documented measurement changes": the author also documents the 18 January link change (A9). Fix: "two documented
  measurement changes that affect the model:" or count it. Rest of S8-3 matches A9/QS2 (13 May = week 19 inside weeks 17-52; first QUIC
  model 83% step).
- **LOW** S8-2 "Each protocol is seen from one national backbone": both datasets come from the same backbone. Fix: "Both datasets come
  from one national backbone."
- Observation (no edit): eset-edtd's weekly F1 collapses to 0.04 in week 18 (recall 0.02) and returns to 0.82 in week 19
  (p19_case_tls_eset-edtd_opera-weather.json). It is fully on the three links (exposure 1.00); a one-week export event inside the test
  window may exist besides 13 May. Not discussed anywhere; relevant to S8-3's "undated change".

## Sec. 9 (related work)

- **MED** S9-2 "as the error of the whole model over time, without tracing the loss to what changed in the traffic
  \cite{pendlebury2019tesseract,liu2023leaf}": wrong for LEAF, whose explainer identifies the features and time intervals that drive the
  drift (arXiv:2109.03011 abstract; SUMMARIES liu2023leaf), and the CESNET detectors cited in S9-1 also name the drifting features
  (mfwdd2024: SIZE_4/DIR_4; cesnetdrift2025). It also critiques two named works. Fix (option b of the PARA, adjusted): "Outside
  encrypted traffic, temporal decay has been measured for malware detectors and for models of cellular networks, and explained, at
  most, by which input features moved \cite{pendlebury2019tesseract,liu2023leaf}." Or drop the clause entirely.
- **LOW** S9-1 "Detectors ... trigger retraining once the distribution changes" over-groups Transcend and CADE, which flag individual
  drifting samples (conformal rejection; contrastive autoencoder) rather than a distribution change. Fix: "Detectors built on this idea
  flag drifting inputs or a changed input or output distribution, in traffic and security as in general machine learning, and trigger
  relabeling or retraining \cite{...}."
- **LOW** S9-1 "labels that encrypted traffic no longer carries": overstates ECH deployment (intro: "As the use of ECH spreads").
  Fix: "labels that encrypted traffic stops carrying once ECH hides the SNI".
- **LOW** S9-3 "traffic-specific variants harden training ... \cite{wang2026unialign,liu2026netttt}": the first group already holds
  traffic works (chen2025drift, deng2026proteus, andresini2021insomnia). Fix: "other variants harden training against drift or adapt
  the model at test time". INSOMNIA pseudo-labels with a separate nearest-centroid estimator, not the model's own predictions; acceptable
  under "or aligns it", no change needed.
- **LOW** S9-5 "serves as well as such an estimate": R5 says the training week's mix is at least as good in every seed and setting.
  Fix: "serves at least as well as such an estimate".
- Checked OK: gama2014 (sudden/gradual/incremental/recurring), kan2021 (self-labeling poisons itself), active-learning group (oracle
  labels: pesek, chen2023, li2025, hwang/LAMDA, OWAD), WF attackers record their own traffic (rimmer, ARES, Holmes), class-incremental
  group, label-shift group (saerens EM, BBSE, RLLS, garg, bai online), new_refs.bib entries match their abstracts (zembruzki: high,
  stable concentration with US hosters growing; doan: CDI penetration doubled; kotzias: longitudinal TLS ClientHello fingerprints;
  frolov: fingerprints change with library updates). Field, not single works, is critiqued except the S9-2 clause above. ETC-specific
  decay measurements (malekghaini2022data, taylor2018appscanner, hynek2024cesnet, jancicka2024noms, cesnetdrift2025) are covered in
  Background (C), so S9-2's "Outside encrypted traffic" is consistent; consider "Beyond the encrypted-traffic studies of
  Sec.~\ref{sec:related}," to make that explicit.

## Sec. 10 (conclusion)

- **MED** S10-1 "shared infrastructure puts the steps of many applications in the same week": a causal claim Sec. 5 avoids ("A server
  network is a coarse proxy ... does not by itself identify a shared server"). Fix: "applications on the same server network often have
  their steps in the same week, as when the full handshakes of Google's servers changed in CESNET-QUICEXT-25."
- **MED** S10-2 vs S10-2b: Sec. 7 now has a detector subsection (7.2) that leads with the QUIC trigger, so S10-2 (no detector) omits a
  whole subsection; S10-2b matches Sec. 7 and D1/D3 (conf step-week recall 59% vs 12% chance at 0.05; QUIC trigger 0.689 vs even 0.675
  at 5 recordings, above all 10 random draws). Recommend S10-2b. In both: "closing up to 88\% of the gap" is CESNET-TLS-Year22 only (R1;
  QUIC has no gap measure); add "on CESNET-TLS-Year22".
- **LOW** S10-2b "steering the labels toward flagged applications ... does not help": R6 shows steering to hindsight steps also does
  not help; "toward changed applications" (as in S10-2) is the stronger, correct statement.
- Checked OK: S10-1 step share vs shuffled (A1/QS2), largest share same clients and servers (A9 45%, QS2 49%), "No unsupervised
  adaptation method we tested follows these steps" (A5d valid comparisons; TLS DANN +0.053 on jumped apps is a flagged, from-scratch
  comparison), 88% (R1 scratch 4 sessions 0.880).

## Style (BRIEF rules)
- No em dashes, no "classifier", no "shift" for drift, no "our model" in the four files. Violations: A-P.H "Class Mix" (above).
  "week~1"/"week~10" appear only in the appendix (allowed there). Model names cited at first use in each appendix section.
