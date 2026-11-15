# N16: mandatory IMC '27 appendices and MEDIC over-positioning (night run, 15 Nov)

Items N10 d1 (ethics / dual use) and c3 (MEDIC positioning). No jobs run (text only). Output draft:
`results/reports/workbench/drafts/12_mandatory_appendices.tex` (11 blocks: A-E.H, A-E-1..4, A-O.H, A-O-1..3, A-G.H, A-G-1).
Verdict: d1 is now drafted. c3 is confirmed: there are 13 over-positioning sites (below). Four are in approved text (three in the Intro, one in the Background), and one is in the registered abstract.

## 1. What IMC 2027 requires (read 15 Nov from conferences.sigcomm.org/imc/2027/cfp and /submission-instructions)

| Item | Where | Rule (quoted or close paraphrase) | Pages |
|---|---|---|---|
| **Ethics** | appendix section headed exactly "Ethics" | "All papers must include, in a clearly marked appendix section with the heading 'Ethics', a statement about ethical issues"; without it the paper "may be rejected". If the work involves human subjects or sensitive data, the issues must be discussed there. Discovered vulnerabilities need a responsible-disclosure statement. IRB: the form asks about human subjects and IRB status, and a copy of the IRB form is required only for human-subjects work. Without an IRB, the Ethics section explains the protocol. | Unlimited ("references and appendices (including ethics discussion)") |
| **Open Science** | appendix section titled "Open Science" (mandatory) | It discloses the open-science approach: which artifacts become public, or why they cannot. The HotCRP form also asks for a declaration (full / partial / no availability). Artifacts are not required at submission. The camera-ready must link to "the dataset, scripts and other artifacts". | Unlimited |
| **Generative AI** | appendix section titled "Generative AI" (mandatory) | "Authors must transparently detail if, where, and how generative AI tools were used". AI-generated phrases or sentences need a footnote. Larger portions of text, graphics or other content must be disclosed in the appendix, stating what was generated and the "specific tools and versions used". Failure "can result in paper rejection". | Unlimited |
| **Prior reviews** | **HotCRP form, not the paper** | "For previously rejected papers": a concise, anonymized bullet list of the key issues the earlier reviewers raised and how each was addressed (about one sentence per item; disagreement allowed). Resubmissions must still include all three mandatory appendices. | n/a |
| References | HotCRP upload | Upload the .bbl as a plain-text reference list. | n/a |
| Body | paper | Up to 13 pages of technical content. Appendices "may not be used to abuse page limits" and "cannot count towards the paper's main contributions". Abstract: recommended at most 200 words. | 13 |

- Unverified: the 2026 page says "Apart from the Ethics section, reviewers are not required to read any of the appendices". The 2027 fetch did
  not show that sentence. NUMBERS (line 147) says "reviewers read only the mandatory appendices". Check the wording on the 2027 page.
- main.tex today has `\section*{Use of AI Disclosure}` *before* `\appendix` and has no Ethics or Open Science section. All three sections must
  go after `\appendix`, with these exact titles (draft 12 does this).

## 2. Draft 12: what is grounded and what needs the author

- A-E-1: the data handling is sourced from the publishers.
  - CESNET-TLS-Year22: client addresses are SHA-hashed with a secret salt, and the operator's research ethics committee approved publication with a
    consent waiver (hynek2024cesnet, PMC11489426).
  - CESNET-QUICEXT-25: no client addresses, and no payload beyond QUIC handshake metadata (Zenodo 10.5281/zenodo.17249078).
  - Both datasets are CC BY 4.0 (Zenodo 10608607 and 17249078).
- A-E-2: a2_jump_taxonomy.py and p17_alt_causes.py re-hash SRC_IP with a keyed blake2b. The key file is `results/anatomy/a2_cache/.srckey`, so make
  sure the artifact does not ship it.
- A-E-3: the dual-use stance cites shamsimukhametov2024ech ("Early Traffic Classification With Encrypted ClientHello", title-level) for "ECH
  traffic is already classifiable". **Author decision:** release the trained weights or not (`\missing`).
- A-E-4: **IRB status** (`\missing`) must match what the HotCRP form says.
- A-O-2:
  - The **artifact URL** is `\missing{artifact URL}`. Per STATUS, the old anonymous.4open.science/r/medic repo still holds the NDSS pipeline, so it
    must be updated before the URL goes in.
  - Code **license** is `\missing`.
  - The mm-CESNET-v2 code is credited to its authors' BSD-3 implementation (memory: models/multimodal_cesnet.py is verbatim cesnet-models plus
    DANN).
- A-O-3: total compute is `\missing`. NUMBERS has GPU-hours per job but no total.
- A-G-1 is moved **verbatim** from main.tex lines 160-170. Two author checks:
  - (a) The version list says "Claude Opus 4.8 and Claude Sonnet 4.6". This night run executed on Claude Opus 5.5, so confirm the list covers all
    versions that were used.
  - (b) IMC asks *what* content was generated. The text says Claude Code "assisted in writing and editing the prose" and that "no section ... was
    generated fully by a model". Any sentence that is still AI-written needs a footnote, or the appendix should name those passages.
- Workbench: build_workbench.py renders `\missing` and `\needcite`. Check that it lists `12_*`.

## 3. Where the paper over-positions MEDIC (exact rewordings; approved text is NOT edited)

The core problem: the emulated lab draws its recordings from the datasets' own **SNI-labeled** sessions (TLS: by SNI; QUIC: by the server-name
map). Its clients are the scored users (S7-11), and lab-recorded ETC labels are standard (Background cites draper2016iscxvpn, aceto2019mirage,
heng2021utmobile, taylor2018appscanner). The 88% needs about 196k labels/week (4 sessions × 180 apps; NUMBERS R1 note "4 sessions per app:
scratch 0.880 (196k/wk, 88%)"). There is also one term per concept to fix: "simulation" (abstract, intro, S10) vs "emulation" (S7-5, S7.H3, S8-1).
Use **emulation** everywhere.

1. **Intro, contribution 3** (`paper/sections/B - introduction.tex`, approved). *Night proposal.*
   - Now: "\textbf{MEDIC, the first method that keeps an ETC model accurate without SNI labels.} It records every application in a lab each week
     and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in simulation"
   - Proposed: "\textbf{MEDIC, a weekly lab-recording protocol for maintaining an ETC model, and its label cost.} It records every application
     in a lab each week and retrains the model. In an emulation whose recordings are sessions drawn from the datasets' own labeled flows, it closes
     up to 88\% of the gap to weekly retraining with every flow labeled, and we measure how this share grows with the labels recorded each week"
   - Why: "first" and "without SNI labels" are both contradicted by the emulation and by prior lab-labeled datasets (N10 B-W1, c3).
2. **Intro P4** (approved). *Night proposal.*
   - Now: "In a simulation on a year of TLS traffic, MEDIC closes up to 88\% of the gap between a static model and weekly retraining on
     ground-truth labels"
   - Proposed: "In an emulation on a year of TLS traffic, in which the lab's recordings are sessions drawn from the dataset's own labeled flows,
     MEDIC closes up to 88\% of the gap between a static model and weekly retraining with every flow labeled"
   - Why: lab labels are also ground truth, so "with every flow labeled" names the anchor (N10 c6). Also, "a method for keeping a deployed ETC
     model current" should be "a protocol for keeping ...".
3. **Intro P1** (approved). *Night proposal.*
   - Now: "Without it, obtaining ground-truth labels means conducting controlled experiments"
   - Proposed: "Without it, the most direct source of ground-truth labels is controlled experiments"
   - Why: destination-prefix maps, DNS, endpoint agents and the non-ECH share are untested alternatives (N10 C-W2, a9/b2).
4. **Abstract** (`paper/main.tex`, the author's registered text).
   - Now: "Without labels or an effective label-free method, operators must record known applications in a lab. We present MEDIC (...), which
     records every application weekly and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in
     simulation."
   - Proposed: "Without SNI labels or an effective label-free method, operators can record known applications in a lab. We present MEDIC
     (...), which records every application weekly and retrains the model; in an emulation built from the datasets' own labeled sessions, it
     closes up to 88\% of the gap to weekly retraining with every flow labeled."
   - This adds +4 words. Recount against the 200-word recommendation.
5. **Background P4** (`paper/sections/C - background.tex`, approved). *Night proposal.*
   - Now: "our experiments show that an operator can still keep a model accurate by generating labels"
   - Proposed: "our emulation indicates that an operator can still keep a model accurate by generating labels"
   - Last sentence now: "A lab that records applications under conditions close to deployment is therefore a practical source of labels for
     maintaining a model."
   - Last sentence proposed: "... is therefore a candidate source of labels for maintaining a model, whose cost we measure in labels per week."
   - Why: lab practicality (effort, devices) is not measured (N10 b9).
6. **S7-1** (drafts/07_medic.tex, unapproved).
   - Now: "once ECH \cite{shamsimukhametov2024ech} hides the SNI, labels come only from recording known applications"
   - Proposed: "once ECH \cite{shamsimukhametov2024ech} hides the SNI, recording known applications gives labels that are correct by
     construction"
   - Why: "only" is the same unsupported premise as item 3.
7. **S9-4** (drafts/09_related.tex).
   - Now: "Once the SNI is encrypted, no oracle labels a given flow, and labels come from recording whole applications"
   - Proposed: "Once the SNI is encrypted, no field of a flow labels it with certainty, and labels that are correct by construction come from
     recording whole applications"
8. **S7-2 + fig_medic** (07_medic; `scripts/anatomy/p10_report_figs.py:726`).
   - S7-2 now: "records a few flows of each". Proposed: "records a few sessions of each".
   - Figure box now: 'every app,\na few flows each'. Proposed: 'every app,\nsome sessions each'.
   - In S7-6, after "four recorded sessions per application", add the footnote "About 196,000 recorded flows a week over all applications."
     (NUMBERS R1).
   - The cumulative bank size behind the 88% is not in NUMBERS: `\missing{cumulative bank size}` (N10 B-W7, c4).
9. **S7-3** (07_medic). **Author decision**: the "from scratch" definition contradicts the BRIEF's MEDIC definition and R1 (at ~900 labels/wk:
   scratch 0.645 = 7%, fine-tune 0.782 = 54%).
   - Option: "Each week MEDIC retrains the whole network on a bank ...: fine-tuning the source model at small budgets and training from scratch
     at large ones, where it scores higher (Fig.~\ref{fig:repair})."
   - Otherwise, state in S7-6 that the 88% configuration is the large-budget one.
10. **S7-5** (07_medic).
    - Now: "Recordings come from the weeks before the scored week, so no recorded flow is scored."
    - Proposed: append ", although recorded and scored flows can come from the same clients (Sec.~\ref{sec:realism})", and add
      `\label{sec:realism}` to S7.H3.
    - Why: client overlap is unmeasured (N10 B-W2, b1).
11. **S7-6** (07_medic).
    - Now: "far more than the best unsupervised method closes". Proposed: "while the best unsupervised method, which has no labels, closes
      little".
    - Now: "close to the upper bound we report". Proposed: "close to fine-tuning with every flow of the recording pool labeled".
    - Why: the QUIC anchor is MEDIC's own K=max fine-tune, so it is circular (N10 B-W6, c7).
12. **S10-2 and S10-2b** (drafts/10_conclusion.tex).
    - Now: "Once ECH removes the SNI, keeping a model accurate takes lab recordings. MEDIC records every application each week and retrains the
      model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in simulation"
    - Proposed: "Once ECH removes the SNI, lab recordings remain a source of labels. In an emulation built from the datasets' own sessions,
      MEDIC records every application each week and retrains the model, closing up to 88\% of the gap to weekly retraining with every flow
      labeled"
13. **main.tex Conclusion P2 (stale, still compiled)**.
    - Now: "MEDIC is our method for this setting. It flags the applications most likely to have drifted ... refits only the classifier's final
      layer ... 33--52\%"
    - Problem: this describes the NDSS MEDIC (a detector plus a last-layer refit), which contradicts S7 (no detector, whole network, 88%). Its last
      line, "adapting the classifier per application was far cheaper", also over-positions.
    - Fix: replace it with S10-2 when the conclusion is applied. The old `D - MEDIC.tex` and `F - experimental_results.tex` are still `\input`
      and describe the same old method.

## 4. Prior-review bullets for the HotCRP form (draft; needs the full NDSS '27 #2164 reviews, anonymized: "a previous version was rejected at another venue")

Source: docs/IMC27_TASK.md §1. These cover only the two summarized reviews.
- *The detector adds almost nothing over labeling uniformly.* We agree. MEDIC now records every application and has no detector. The confidence
  signal is evaluated separately: it times recordings on CESNET-QUICEXT-25 and does not tell which applications to record.
- *It is unclear how representative lab labels would be collected.* Labels are emulated as sessions (one client, one server network, one day,
  used a week later). We measure the cost of a stale device, another server network, lag and the recording interval, and state the remaining
  gap as a limitation.
- *Drift claims rest on one dataset.* We add CESNET-QUICEXT-25 (a second protocol, two years later), a second model (FS-Net), other training
  weeks and cutoffs, and an external vantage (MAWI) for one event.
- *No security angle or threat model.* We resubmit as a measurement study. The Ethics appendix states the dual-use position on classification
  under ECH.

## 5. NUMBERS block text for the orchestrator (A00b, replaces lines 149-150)

```
- Mandatory appendix sections, exact titles, after \appendix, no page limit: "Ethics" (statement required; human subjects/sensitive data
  discussed; IRB form only for human-subjects work; disclosure if vulnerabilities), "Open Science" (what is released or why not; camera-ready
  links dataset, scripts, artifacts; HotCRP declares full/partial/no), "Generative AI" (if, where, how; tools and versions; AI-written
  sentences footnoted). Prior reviews: HotCRP form only (anonymized bullets: issue + how addressed). Checked on the IMC 2027 pages 2026-11-15
  (N16); draft: results/reports/workbench/drafts/12_mandatory_appendices.tex.
```
