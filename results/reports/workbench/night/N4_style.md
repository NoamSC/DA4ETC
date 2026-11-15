# N4: Sec. 6 (drafts/06_adaptation.tex) night fix + style pass, 15 Nov

Backup: archive/results/reports/workbench/drafts/06_adaptation.night_N4.tex. No block was approved, so all were open to rewrite.
I applied every Sec. 6 item from N2_factcheck_s6-7.md. Review page rebuilt (not published) and renders.

## Per block
- **S6.H0**: unchanged.
- **S6-1**: the opening "A deployed model keeps receiving unlabeled traffic..." repeated the approved background (C, para 2), so the
  block now opens with what the section does. Validity rule rewritten (N2 MED): a difference counts as adaptation only against a
  model that differs only in the adaptation. That is the static model if the method starts from it *and adds no training on labeled
  rows*, otherwise a matched control. Proteus no longer passes on its start alone, which matches A5d and S6-3.
- **S6-F1**: caption now reads "Dashed (left, last 12 weeks)" (N2 LOW). **Orchestrator:** the panel titles in fig_maintenance.png still
  carry "(trained on week 16)" / "(trained on 2024-W41)", which breaks the caption rule. That is a p10 edit, which I did not make.
- **S6-2**: "at or below" -> "level with it or below it" (AdaBN 0.628 vs static 0.625). The DroidEvolver++ control sentence no longer
  has an ambiguous "its": the frozen pool is far above the updated pool but below static (0.572 / 0.157 / 0.634, A5d). "With a
  matched comparison" -> "that meet this rule", so one term ties back to S6-1.
- **S6-3**: (N2 HIGH) deleted the week-1 DANN control sentence. It came from the archived old-backbone run, which reported forward
  accuracy, and the Protocol forbids mixing that backbone in. The block now ends "...was not run for this model, so we do not count
  its small gain as adaptation", which fits the intro's "little to no improvement". The TLS flags are stated, not hidden: UniAlign and DANN
  train from scratch, and Proteus adds labeled source training. UniAlign is now named as the one flagged method that *does* have a
  matched control (the A5d alpha-0 run). The old text called all three "not matched", but under the A5d rule UniAlign's alignment loss
  is a valid measurement.
- **S6-4**: "every comparison is matched" -> "meets the rule". The detail of how the source model was trained is cut to one clause and
  a pointer to Sec. 3 (approved S3-3 covers convergence).
- **S6-5**: the mechanism clause is softened per N2 ("a method that adapts to the week's traffic as a whole also changes the predictions
  for them"). The TLS caveat now names the methods "which do not meet the rule" (Proteus does start from static, so "lack a matched
  control" was imprecise for UniAlign). "Matched controls" -> "controls" on QUIC, because the control for AdaBN, TENT and CoTTA is
  the static model.
- **S6-6**: text left unchanged, since the flag is open for the author.

## For the author
1. **S6-6 merge with S7-11 (recommendation: drop S6-6).** Its first sentence (labels must come from recording known applications)
   repeats approved background C para 3 and draft S7-1 ("Keeping a model accurate therefore takes new labels ... only from recording
   known applications"). Its second sentence (recording less often than weekly costs more) repeats S7-11. If you want a bridge to
   Sec. 7, N2's fix still works: keep only its first sentence. But S7-1 already makes the bridge.
2. **TLS DANN's small gain above static.** Without the week-1 control, the text no longer explains this gain; it only declines to
   count it. A per-week lambda-0 control on the week-16 model (~70 GPU-h, A5d) would settle it. Without it, the current wording is
   the honest one.
3. **S6-5 closing sentence** ("This fits the anatomy...") borders on a takeaway. It is kept because it links back to the intro's "lower
   the accuracy of those that did not". Cut it if you read it as a summary.
