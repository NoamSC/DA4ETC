# MEDIC paper — briefing before your review

*Written 2026-07-13, after the Related-Work build-out and three critic rounds.
Read this first; everything below is already reflected in `main.tex` /
`main.pdf` (7 pages) and the Overleaf bundle.*

---

## 1. Where the paper stands

| Section | State |
|---|---|
| Abstract | Final draft, three critic rounds applied |
| I. Introduction | Final draft (spectrum framing, Table I, 4 contributions, Figs. 1–2) |
| II. Key Finding | Final draft (Setting / Anatomy / Decomposition / Adaptation, Figs. 3–7, Table II) |
| III. MEDIC | Final draft (Detection with Eq. 1, Targeted Repair) |
| IV. Results | **Empty — yours to write.** Notes block inside lists everything it must cover |
| V. Related Work | Final draft (5 paragraphs, ~30 citations) |
| VI. Conclusion | **Empty — yours to write** |
| App. A (estimators), B (joint evaluation), C (case study), D (week-10) | Written |

## 2. The important changes of this session

**Method renamed** DART → **MEDIC (Minimal Effort Drift Identification and
Correction)** everywhere, including regenerated figure legends.

**Honest-numbers corrections** (the ones you'd want to know about):
- The Fig. 1 "Ours" run uses **K=10** labels per flagged application-week
  (not "a few dozen"), totaling **32,890 labels over the 36 deployment
  weeks** = **0.4% of one 8.26M retrain** = **~0.01% of weekly retraining**.
  The old 25k / 0.3% / 0.006% figures came from the prototype-era cost table
  and are gone.
- The 77%/80% step statistics **include** the 13 week-50 holiday steps; the
  paper now also reports the holiday-excluded variant (**89/133 = 67%,
  carrying 71%**), computed from `results/critics/step_vs_ramp_fits.json`.
- The step/ramp fits are on **per-application F1**, not recall (the figure's
  colorbar was right; the prose was wrong and is fixed).
- Fig. 1's caption claimed MEDIC and the untouched model "start together" —
  false; MEDIC **starts below** and overtakes around week 27. Caption now
  says so (this is the "starts lower" honesty item from the professor-summary
  round; it had regressed).
- Table II's DANN rows are not column-subtractable (paired Δ over different
  week coverage: TLS DANN covers 52/53 weeks, QUIC 3/4); the caption now
  explains this instead of hiding it.
- Appendix D's "global alignment gained only across this global event" is
  scoped to this dataset (QUIC's +0.053 has no such event and is disclosed
  in II-D).

**Scope decisions**
- Main text = single clean regime; the **week-10 sensor event, the second
  regime, the λ=0 control, and the 55% number live in Appendix D**, framed as
  a natural control ("does global correction succeed when the change is
  global?"). Grep `TODO(week10)` for restoration points; the abstract's 37%
  would become 37–55%.
- The reference week is never named in prose (your call); all figures were
  regenerated so they no longer leak it.

**Terminology** (enforced paper-wide; the canon lives in the comment block at
the top of main.tex): application (never class/service), features (never
signature), feature shift vs. volume swing (label shift), untouched model
(never frozen), applications drift / performance degrades / only the model
breaks, "jump" for the phenomenon ("teleported" once, Fig. 2, your choice).
Figures were regenerated to obey the same vocabulary (9 images + the
two-panel Appendix D figure).

## 3. Papers added to the bibliography (with why)

**Cited from the Introduction**
- **Bovenzi et al., TNSM 2023** — benchmark of class-incremental learning for
  traffic classification; the "middle of the spectrum" (labeled incremental
  updates) example.
- **Chen, Ding & Wagner, USENIX Sec 2023** — active learning keeps an Android
  malware detector current on a 1–2% label budget; the strongest
  label-efficiency result in the security-maintenance line.

**Related Work ¶1 — evidence of degradation**
- **Han et al., Computer Networks 2026** — first ETC survey treating drift as
  a deployment concern (anchor citation).
- **Malekghaini et al., IFIP Networking 2022** — two SOTA DL classifiers lose
  33–41 accuracy points over two years of real ISP traffic.
- **Taylor et al., TIFS 2018 (AppScanner)** — smartphone-app fingerprints age
  measurably within six months.
- (Existing: TESSERACT, the dataset paper, Jančička NOMS'24, Soukup arXiv'25
  — the last finds 83/159 applications drifted, a third never did.)

**Related Work ¶2 — detection-triggered retraining**
- **Jordaney et al., USENIX Sec 2017 (Transcend)** + **Barbero et al., S&P
  2022 (Transcendent)** — conformal evaluation flags an aging classifier and
  quarantines untrustworthy decisions for labeling.
- **Yang et al., USENIX Sec 2021 (CADE)** — detects and explains individual
  drifting samples via a contrastive embedding.
- **Liu et al., CoNEXT 2023 (LEAF)** — detect/explain/mitigate for cellular
  KPI models; observes frequent naive retraining can hurt (their negative
  transfer).

**Related Work ¶3 — label-free adaptation**
- **Liu et al., IoT-J 2026 (NetTTT)** — first test-time training for ETC;
  never evaluated under real temporal drift (single-snapshot splits).
- **Chen et al., arXiv 2025** — self-evolving ETC via high-confidence
  pseudo-labels; per-category drift counters (the one that *does* localize),
  no feature/volume separation.
- **Deng et al., NDSS 2026 (Proteus)** — continuous unsupervised fine-tuning
  of WF attacks; its per-website drift analysis independently confirms
  asynchronous per-application drift.
- **Wang et al., arXiv 2026 (UniAlign)** — training-time global statistics
  alignment (kept out of the "updates from live traffic" claim — it is
  domain generalization, not deployment-time adaptation).
- **Xu et al., EuroS&P 2019 (DroidEvolver)** + **Kan et al., AISec 2021** —
  the self-updating detector and the follow-up that showed it poisons itself
  (the poisoning is Kan's finding, not DroidEvolver's).

**Related Work ¶4 — label-efficient updates**
- **iCaRL (CVPR 2017)**, **EWC (PNAS 2017)** — CIL classics.
- **Cerasuolo et al., Computer Networks 2024 (MEMENTO)**, **Zhang et al.,
  TIFS 2025** — CIL ported to encrypted/malware traffic; change = new-class
  arrival with curated labels.
- **Li et al., NDSS 2025** — few-shot adaptation to drifted malware.

**Related Work ¶5 — label-free monitoring (closest to our detection)**
- **Rabanser et al., NeurIPS 2019 (Failing Loudly)** — two-sample tests on the
  model's own outputs as the practical shift detector (BBSE's companion).
- **Garg et al., ICLR 2022 (ATC)** — estimates a model's accuracy from
  unlabeled data.
- **Han et al., NDSS 2023 (OWAD)** — normality-shift detection + adaptation
  with reduced labeling; the closest full-loop analogue, in anomaly
  detection.
- **Bai et al., NeurIPS 2022**, **Baby et al., NeurIPS 2023** — online label
  shift: reweight a deployed classifier as shares change, features assumed
  fixed (exactly the benign axis MEDIC ignores).
- **Deng et al., S&P 2023 (ARES)** — one classifier per website (targeted
  update precedent); **Deng et al., CCS 2024 (HOLMES)** — per-website
  drift-triggered region updates, but supervised.

The positioning sentence all of this feeds: nobody combines label-free
**per-application** detection with label spending targeted by that detection.

## 4. What the three critic rounds caught (and fixed)

- **Round 1** (109 findings): banned-word purge into captions, jargon at
  first encounter (feature space, embedding, entropy, BBSE, t-SNE,
  closed-world, TTA), the wrong figure cited for the "new region" claim, the
  "several times more than label-free methods" misframing (they achieve ~0),
  em-dashes rendered by `---` in Table II, five "exactly"s, "catalogue".
- **Round 2** (67 findings): the K=10/holiday-inclusion/F1-vs-recall honesty
  items above; figures not obeying the prose vocabulary (9 regenerated);
  Appendices A/B were bare headings cited as evidence (now written);
  Related-Work factual slips (UniAlign, DroidEvolver, cesnetdrift).
- **Round 3** (49 findings): Fig. 1 "start together" falsehood; caption/image
  mismatches (purple 6-month line, Fig. 5's three-band taxonomy vs. the
  102/133 fit, t-SNE color-encodes time); phrase refrains ("by the final
  quarter" ×5, "gains almost nothing" ×4); Appendix A's straw-man paragraph;
  the two-panel Appendix D figure leaking week identities (regenerated).

Round 3's style critic judged the remaining prose "authored"; its named
most-human paragraph is Appendix C's vendor-coincidence hedging.

## 5. Open items (in rough priority order)

1. **Write Section IV (Results).** The notes block in main.tex lists what it
   must cover, including two promises the text already makes: threshold/latch
   calibration (promised by III-A) and the detection protocol behind
   Appendix A's AUROC numbers. Also: when printing the 0.614/0.700/0.851
   triple, the rounding must reconcile with the abstract's 37% (raw division
   gives 36.3%). Detection headline available: AUROC 0.70 (MEDIC) vs. 0.63
   (raw entropy) vs. 0.59 (feature distance) under benign volume spikes.
2. **Write Section VI (Conclusion).**
3. **Contribution 2 has no numeric support until Results lands** (the AUROC
   evidence exists only in comments).
4. **Nine `% VERIFY` tags in the bibliography** (bovenzi2023cilbench,
   han2026etcsurvey, taylor2017appscanner, liu2023leaf, wang2026unialign,
   kan2021investigating, cerasuolo2024memento, li2025revisiting,
   bai2022online) — check venue/year/authors before submission.
5. **`TODO(week10)` decision** — keep the degraded regime in Appendix D or
   restore to the body (abstract becomes 37–55%).
6. **Table I time-basis nit** — retrain rows are per-year, MEDIC's 33k is
   36 weeks (caption discloses; a per-year normalization would be ~48k).
7. **Camera-ready toggles** — remove `\raggedbottom`, the terminology comment
   block, and remaining TODO comments (grep `TODO(camera-ready)`).
8. **Git** — the entire rewrite is uncommitted working-tree state.
9. Two forks from earlier are still un-adjudicated: the Fig. 1
   6-month-retrain placement study (week 41/42/43) and the high-quality
   t-SNE refit; neither blocks anything.

## 6. Numbers you can quote (all verified against run artifacts)

| Claim | Value | Source |
|---|---|---|
| Gap closed, final quarter (last 12 weeks) | 37% (0.614 / 0.700 / 0.851) | detv5 W16 log + weekly-retrain diagonal |
| Same, Appendix D regime | 55% | detv5 W1 log |
| Whole-year means | 25% / 50% | same |
| Label cost | K=10 × 3,289 flagged app-weeks = 32,890 | detv5 W16 log |
| = of one retrain / of weekly retraining | 0.4% / 0.011% | 8.26M ref-week labels |
| Step-like degraded apps | 102/133 (77%), 80% of lost F1 | step_vs_ramp_fits.json |
| Holiday-excluded | 89/133 (67%), 71% | same |
| Detection AUROC (volume-spike stress) | 0.70 vs 0.63 vs 0.59 | isolation sweep (for Sec. IV) |
| DANN deltas | +0.006 TLS / +0.053 QUIC / +0.011 CW; App. D +0.067 (+0.007 retrain, +0.001 pre / +0.071 post) | Table II runs, λ=0 control |
