---
name: verify-citations
description: Verify the paper's bibliography for hallucinated or inconsistent references. Checks every \bibitem in paper/main.tex against \cite usage and SUMMARIES.md (offline, hermetic), and optionally against arXiv+Crossref to confirm each entry is a real paper (--online, results cached). Use when asked to audit citations, check the bibliography, or confirm references are real / not hallucinated.
---

# verify-citations

Hermetic citation auditor for the MEDIC/NDSS paper. The source of truth is the
hand-written `thebibliography` block in `paper/main.tex` (the `\bibitem` list).
`references.bib` is stale and is intentionally ignored.

## When to use
- "check the bibliography / citations", "are any references hallucinated",
  "did we invent a bibitem", "audit the references before submission".

## How to run
Always from the repo root, with the ml2 python:

```bash
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# LAYER 1 — offline, deterministic, no network. Fast. Run this first.
$PY .claude/skills/verify-citations/verify_citations.py

# LAYER 2 — confirm each entry is a REAL paper (arXiv + Crossref).
# First run needs network; results cache to paper/litrature/.citation_cache.json,
# so a later plain run replays the cached verdicts offline (hermetic).
$PY .claude/skills/verify-citations/verify_citations.py --online

# Re-resolve everything, ignoring the cache:
$PY .claude/skills/verify-citations/verify_citations.py --refresh
# One key only / machine-readable:
$PY .claude/skills/verify-citations/verify_citations.py --only chen2025drift --online
$PY .claude/skills/verify-citations/verify_citations.py --json
```

Note: this cluster's login node may block outbound HTTP. If `--online` reports
`arxiv-error`/`crossref-error` for everything, run it from a networked host (or
a SLURM node with egress) once to populate the cache, then commit the cache so
`--online`-free runs stay reproducible.

## What it checks
Layer 1 (hermetic, always):
- `undefined-cite` (ERROR): a `\cite` key with no matching `\bibitem`.
- `duplicate-key` (ERROR): a `\bibitem` key defined twice.
- `unused` (WARN): a `\bibitem` never cited.
- `key-year` (WARN): key says e.g. 2020 but the entry prints 2021.
- `summ-year` / `summ-author` (WARN): the entry disagrees with its
  `SUMMARIES.md` Citation line.

Layer 2 (`--online`, cached). Each entry is resolved against four sources —
**arXiv** (by id and title), **DBLP** (best for USENIX/ICLR/NeurIPS/JMLR),
**OpenAlex** (broad, incl. TPAMI and pre-2005), **Crossref** — and the best
title match wins (year-agreement breaks near-ties). Verdicts:
- `CONFIRMED`: title (>=0.85) + first author + year match a real record.
- `MISMATCH:<field>` (WARN): a genuine title match but a field disagrees.
- `NOT-FOUND` (ERROR): no source has a matching-title record — the strongest
  fabrication signal; check the entry by hand.

Robustness: `_get` retries on connection resets (DBLP rate-limits under load);
the cache is written after *every* entry, and a plain `--online` run **reuses
only CONFIRMED cache rows and re-resolves NOT-FOUND/MISMATCH ones** — so it is
self-healing after a transient API failure and cheap to re-run. A full cold
`--refresh` of all 64 entries can exceed a 10-min wrapper timeout; prefer
`--online` (incremental) over `--refresh` unless entries actually changed.

Exit code is 1 if any hard errors exist, else 0. `key-year`/`MISMATCH`/`unused`
are often legitimate (preprint vs published year, deliberately-kept references) —
treat warnings as "look", not "wrong".

Last full pass (2026-08-18): **64/64 CONFIRMED, 0 hard errors** — no hallucinated
bibitems. 9 advisory warnings (7 unused entries, 1 preprint-vs-published year on
`li2016adabn`, 1 accent artifact on `mfwdd2024`). Cache committed at
`paper/litrature/.citation_cache.json` so `--online`-free runs replay hermetically.

## Adding real ground truth (optional, most hermetic)
If source PDFs are ever placed in `paper/litrature/<key>.pdf`, that becomes a
fully offline way to confirm a paper exists. The script does not yet parse PDFs;
extend `resolve_entry` to prefer a local PDF's embedded title/metadata before
falling back to the network.
