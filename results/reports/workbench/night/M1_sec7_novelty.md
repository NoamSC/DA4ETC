# M1: Sec. 7 budget framing and N21 novelty proposals (15 Nov, author's morning decisions)

Old Sec. 7 kept at `archive/results/reports/workbench/drafts/07_medic.night_M1.tex`. Old slot files kept at
`archive/results/reports/workbench/{intro,background}_slots.night_M1.py`. paper/ was not edited.

## (1) Sec. 7 reframed (author: "88% is still an upper bound; each lab will choose its budget, we tell it how to invest it")
Every changed block has an `| M1 ...` note on its % PARA header. The 7.1-7.4 structure is kept.
- **S7-1**: the opener now says the operator chooses the budget, and that the section reports what each budget recovers and how best to spend it.
- **S7-2**: "the weekly budget" -> "the operator's weekly budget". The equal split over applications is unchanged.
- **S7-3**: replaces option (b) ("from scratch on both"). MEDIC fine-tunes the source model at small budgets and trains from scratch only at large ones, where that scores higher (R1). The ablation pointer for partial retraining was dropped for the page budget; 7.4 still covers it.
- **S7.H1**: "Accuracy Recovered by Lab Labels" -> "Accuracy Recovered per Budget". A longer header wrapped to two lines.
- **S7-5**: the CESNET-QUICEXT-25 reference changed. The old text compared against "fine-tuning on the same flows"; it now reads "macro-F1 against no update". Reason: full-pool fine-tuning is now part of MEDIC itself, not an outside reference.
- **S7-6 (main result)** now covers both ends of the budget:
  - Realistic end: fine-tuning on five flows per application closes about half of the gap (R1, 54%). It still closes about half on clients the lab never recorded (R8, 49.8%).
  - Upper end: training from scratch closes up to 88% (R1, 0.880), stated as an upper bound with a pointer to sec:realism (R7).
  - CESNET-QUICEXT-25: a few dozen flows per application lift macro-F1 above no update and DANN (R4: fine-tune at 25 flows 0.700, against 0.655 and 0.638). Fine-tuning beats training from scratch even on the whole pool (0.847 vs 0.817).
  - "Up to 88%" matches the abstract, P6 and P7.
- **S7-12**: the ablation is now the opposite choice, training from scratch at small budgets (header "From scratch at small budgets"). The five-flow result and the full-pool QUIC comparison moved to S7-6. The `\missing` is kept.
- **S7-13**: "as MEDIC" -> "as MEDIC at its largest budget" (R9 is matched to the 0.880 run).
- **Page budget** (scratch full draft, `build_fulldraft_m1.py` = N33's build writing to `fulldraft_m1/`):
  - REFERENCES at p13 R, y=423, the same as the baseline built from the pre-M1 file (N33: y=423). The section did not grow.
  - 0 LaTeX errors, 0 undefined references, 4 overfull hboxes (as before).

## (2) N21 novelty proposals staged on the review page
- **intro_slots.py P7**: status changed to `proposed`, with 3 `prop` notes holding the exact text for items 1-3 and a "keep first" option where N21 had one.
  - My change to N21's item 1: "over a year of TLS and QUIC traffic" -> "on TLS and QUIC backbone traffic", because CESNET-QUICEXT-25 spans 30 weeks.
  - Item 2: the note flags the same year/30-week nuance.
  - Item 3 keeps "up to 88%".
- **background_slots.py B2**: status changed to `proposed`, with a `prop` note holding N21's replacement for the sentence ending "... have not been measured."
- Review page rebuilt (`build_workbench.py`). It renders P7 and B2 as proposed. Not published.

## For the author
- **S8-5** (08_limitations.tex, not edited): it still says the reported configuration is "training from scratch and the number of sessions per application". This remains true for the 88% end. The fine-tune/from-scratch switch point is also chosen on the scored weeks, so you may want it to say "the retraining mode at each budget".
- **S7-6** drops the explicit "one short session" cost argument for 88%. The upper-bound reasoning is in S7-11b and Appendix G.
