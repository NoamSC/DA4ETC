# Paper writing rules — MEDIC INFOCOM submission (2026-07-18)

Single source of truth for the critic loop. Each cluster below gets its own
sentence-by-sentence critic pass over `paper/main.tex`.

## Cluster A — Terminology (banned words, fixed vocabulary)
1. "application" is the thing the model predicts. NEVER "class" or "service"
   in prose (in math, $c$/$k$ indices are fine; "closed-world" is fine).
2. NEVER "covariate". Use "feature shift" / "feature drift". ONE sanctioned
   exception (author-ruled 2026-07-22): the Sec. III-C formal gloss
   "a feature shift, or covariate shift in the machine-learning literature".
3. NEVER "flat" (the old name for MEDIC-wide / random labeling). Use
   MEDIC-wide, or "spread across all applications".
4. NEVER "signature". Always "features".
5. NEVER "frozen" for the deployed model. Use "untouched model" (in the
   benchmark-protocol context of Sec. III, "kept fixed"/"deployed" is fine).
6. NEVER "volume swing" (rule reversed 2026-07-19). The harmless phenomenon
   is "application-distribution shift" / "a shift in the application
   distribution"; "label shift" only as the formal ML gloss. "global change" /
   "per-application change" (never "global distribution shift"). Literal
   "volume" only where physical (e.g. "regardless of volume").
7. Applications DRIFT; performance is DEGRADED; only the MODEL "breaks".
8. The method is the MEDIC family, members MEDIC-narrow and MEDIC-wide.
   Acronym expanded once in the abstract, once in the intro.
9. NEVER "poaching"/"poach" (2026-07-22). Describe the effect plainly: a
   repaired application "pushes its errors onto" / "takes flows from" the
   applications it is most confused with. Same register as the rest of the
   prose, no hunting metaphor.
10. NEVER "handful" (2026-07-22). Use "a few" with the concrete noun
    ("a few fresh labels per flagged application").
11. NEVER "benign" (use "harmless") and never call MEDIC "a monitor" (it is
    an algorithm; "detector" names the component).

## Cluster B — AI-writing tells (style bans)
1. No em-dashes or spaced hyphens as punctuation ("--" as a dash in prose).
   Rewrite with commas, colons, or separate sentences. (LaTeX ranges like
   0.05--0.22 and page ranges are fine.)
2. No "it is not X, it is Y" / "not X but Y" contrast scaffolding.
3. No rule-of-three rhetorical lists ("X, Y, and Z" used for cadence rather
   than content), no "crucially/importantly/notably/interestingly".
4. No empty intensifiers ("very", "significantly" without a number), no
   "delve", "leverage", "showcase", "highlight".
5. No sentence that only announces what the next sentence will say.
6. Prose paragraphs, not bullet lists, in the body.

## Cluster C — Flow and coherence
1. Every sentence must be motivated by the previous one and set up the next;
   flag any sentence that could be deleted without breaking the chain, and
   any jump where a reader would ask "why are you telling me this now?".
2. One claim per paragraph; the first sentence states it, the rest support it.
3. Every number/term used must already have its context (protocol, dataset,
   week window) established or attached.
4. Cross-references (figures, tables, appendices, sections) must point where
   the reader actually needs to go, and every figure/table must be referenced.

## Cluster D — Honesty and reviewer attack surface
1. No claim beyond what the artifacts support; every caveat that exists in
   PAPER_MASTER stays in the paper (subset protocols, single-seed points,
   idealized bounds, backbone-dependent label efficiency, inactive mix
   correction on Tor).
2. Comparisons must be protocol-matched or explicitly tagged when they are
   not (5-week subset vs 12-week final quarter; deployable vs idealized wide).
3. Priority claim stays scoped exactly: "first year-scale account of
   maintaining a deployed encrypted-traffic classifier per application,
   without full retraining, on a small, quantified labeling budget"; nearest
   rivals (chen2023continuous, andresini2021insomnia) cited and differentiated.
4. Nothing promised that is not delivered ("we show below" must resolve).
5. Double-blind: no author-identifying text; the proprietary dataset stays
   "anonymized for review".

## Cluster E — Numbers and internal consistency
1. Every number matches PAPER_MASTER.md / results/critics artifacts:
   canonical W16 anchors 0.573 / 0.718 / 0.727 deployable (0.729 idealized) /
   0.806; labels 4,916 episode (~28,600 upper bound) / 46,800 / 8.28M single
   retrain / 430M yearly; W1 regime 71%, 0.677 vs 0.666.
   FT sweep (5-wk subset): 0.612/0.633/0.665/0.689/0.714/0.725/0.772 at
   137..7200, anchors narrow 0.710 wide 0.717 deployed 0.563 oracle 0.790;
   FT at wide budget (12-wk FQ, balanced) 0.698. Seeds: 0.718±0.001,
   0.727±0.004, wide ahead 5/5. Label-free tau 0.018 -> FQ 0.736.
   Backbones (bootstrap tau): attn 0.665 -> 0.750/0.755 (retrain 0.918),
   FS-Net 0.534 -> 0.664 narrow / 0.647 wide (retrain 0.817).
   Detection: surge AUROC residual 0.70 / entropy 0.63 / feature-dist 0.59;
   conformal 0.890; ATC 0.897 local, +2.5-3.3 global bias.
2. The same quantity must read the same everywhere (text, tables, captions,
   appendices); protocol-tagged where runs differ (0.665 vs 0.670 ladder).
3. Percentages recompute correctly from their anchors.

## Cluster F — Plain language for a networking reviewer
1. Every method named in prose gets a half-sentence of what it does at first
   use; no unexplained ML jargon (e.g. "sampler", "null", "head") without a
   plain-language anchor.
2. Sentences short enough to parse once; no nested parentheticals beyond one
   level.
3. Efficient wording: flag any phrase whose deletion loses nothing.

## Mechanics (checked by the build, not a critic)
- <= 9 pages technical content, references may spill to page 10 only.
- 0 undefined citations; no meaningful overfull boxes.
- Missing experiments are marked in main.tex as `% TODO(EXPERIMENT ...)`.
