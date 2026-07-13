#!/bin/sh
# Build a paper PDF locally with the TinyTeX install set up on 2026-06-20.
# Usage: sh paper/build_pdf.sh [name]   (default: main; run from anywhere)
# Aux files go to build/; the PDF is copied next to the source.
export HOME=/home/anatbr/students/noamshakedc/env/tinytex_root
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"
cd "$(dirname "$0")"
NAME="${1:-main}"
mkdir -p build
if ! pdflatex -interaction=nonstopmode -output-directory=build "$NAME.tex" >/dev/null; then
    echo "BUILD FAILED (pass 1) — not copying a stale PDF. Errors:" >&2
    grep -A2 '^!' "build/$NAME.log" | head -20 >&2
    exit 1
fi
pdflatex -interaction=nonstopmode -output-directory=build "$NAME.tex" | tail -3
cp "build/$NAME.pdf" "$NAME.pdf"
echo "wrote $(pwd)/$NAME.pdf"
