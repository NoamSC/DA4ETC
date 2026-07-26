---
name: subagent-return
description: Constrain what a spawned da4etc subagent returns to the parent — schema-only facts (job ids, dir→weights mappings, key numbers, one-line verdict), not re-derivable prose. Use when writing a prompt for the Agent tool, or when a subagent is about to fan out on investigation/watch/analysis work, to stop the largest token sink in this repo (verbose agent report payloads the parent must re-ingest).
---

# subagent-return

Subagent **return payloads are the single largest token sink** in this repo's sessions: a fan-out agent burns 30k–85k tokens internally, then hands the parent a long prose report that the parent must read back into its own context. Most of that prose is re-derivable narration. This skill enforces a tight return contract so agents return *facts*, not *essays*.

## When to use

- Whenever you write a prompt for the **Agent tool** (any subagent_type).
- Before an agent fans out on noisy work: grep sweeps, log trawls, SLURM watching, partition/fairness audits, per-week analysis.
- Anytime a return is about to carry numbers that will land in the paper or a status file.

## The contract — put this at the END of every subagent prompt

> **Return format (strict).** Your final message IS the return value the parent ingests — it is not shown to a human. Return ONLY these fields, nothing else. No preamble, no restating the task, no reasoning narration, no "next steps".
> - `verdict:` — one line, self-contained (readable by someone who never saw the task).
> - `numbers:` — the key values, each as `label = value` (metric, count, AUROC, F1, cost). Include the protocol/regime tag if one applies (e.g. P2, Week-1 vs Week-16).
> - `artifacts:` — job ids, `dir → weights.pth` mappings, output paths that actually exist (state "verified exists" or "not yet written").
> - `caveats:` — only load-bearing ones that change how the parent should trust a number. Skip if none.
>
> Omit any field that is empty. Do not pad. If you found nothing, say so in one line.

## Prefer a JSON schema when the parent will parse it

If the parent (or a `Workflow` script) consumes the result programmatically, force structured output instead of prose. Give the agent a schema and have it return only the validated object:

```json
{
  "verdict": "string",
  "numbers": {"<label>": "<value>"},
  "artifacts": {"job_id": "string", "weights": {"<dir>": "<path>"}, "exists": true},
  "caveats": ["string"]
}
```

In a `Workflow` script pass this via the `schema` option to `agent()` — validation happens at the tool layer and the agent retries on mismatch, so the parent never parses prose.

## Rules of thumb

- **One-line verdict is the only thing the parent always reads.** Make it stand alone; "confirmed" or "done" is not a verdict.
- **Numbers over narration.** If the agent re-derived a value the parent already has an anchor for (untouched 0.573, flat 0.727, MEDIC 0.700, retrain 0.806), it should reference the anchor, not re-explain it.
- **Verify artifacts before reporting them.** An agent must not report a job's output number as real until the file exists and matches the expected schema — that check is what `observe-experiment` is for; use it rather than re-implementing a sacct watcher inline.
- **Caveats are load-bearing only.** A caveat that doesn't change a trust decision is narration; cut it.
