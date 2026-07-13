#!/bin/sh
# Collect every figure referenced by a tex file into paper/figs/ (flat),
# so the paper dir is self-contained and uploads to Overleaf as-is
# (main.tex + IEEEtran.cls + figs/ at the project root).
# Usage: sh paper/collect_figs.sh [name]   (default: main; run from anywhere)
# Re-run after regenerating any figure to refresh the copies.
cd "$(dirname "$0")"
NAME="${1:-main}"
mkdir -p figs
FIGS=$(grep -o '\\includegraphics\[[^]]*\]{[^}]*}' "$NAME.tex" | sed 's/.*{\(.*\)}/\1/')
missing=0
for f in $FIGS; do
    found=""
    for d in ../figs ../figs/repair ../figs/critics ../figs/wf_temporal; do
        if [ -f "$d/$f" ]; then found="$d/$f"; break; fi
    done
    if [ -n "$found" ]; then
        cp "$found" "figs/$(basename "$f")"
        echo "copied $found"
    else
        echo "MISSING: $f (not found under ../figs{,/repair,/critics,/wf_temporal})" >&2
        missing=1
    fi
done
echo "-> $(ls figs | wc -l) figures in $(pwd)/figs"
exit $missing
