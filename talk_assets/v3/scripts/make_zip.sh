#!/bin/bash
# Build talk_assets/dist/talk_assets_v3.zip (REPORT.md, data/ CSV+JSON, scripts/, quicklook/). Large run outputs (prediction
# npz, model weights, downloads) stay on disk; their paths are in REPORT.md. Run from the repo root: bash talk_assets/v3/scripts/make_zip.sh
set -e
cd /home/anatbr/students/noamshakedc/da4etc
S=$(mktemp -d)
mkdir -p $S/talk_assets_v3/data $S/talk_assets_v3/scripts/reused_from_talk_assets $S/talk_assets_v3/quicklook
cp talk_assets/v3/REPORT.md $S/talk_assets_v3/
find talk_assets/v3/data -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' \) -exec cp {} $S/talk_assets_v3/data/ \;
[ -d talk_assets/v3/data/a_quic_ft ] && mkdir -p $S/talk_assets_v3/data/a_quic_ft && cp talk_assets/v3/data/a_quic_ft/*.json $S/talk_assets_v3/data/a_quic_ft/ 2>/dev/null || true
cp talk_assets/v3/scripts/* $S/talk_assets_v3/scripts/
for f in b2_tta_quic.py b2_score.py b3_dann_quic.py b4_tls_tta_score.py talk_gpu.slurm talk_cpu.slurm; do cp talk_assets/scripts/$f $S/talk_assets_v3/scripts/reused_from_talk_assets/; done
cp talk_assets/v3/quicklook/*.png $S/talk_assets_v3/quicklook/ 2>/dev/null || true
mkdir -p talk_assets/dist
rm -f talk_assets/dist/talk_assets_v3.zip
(cd $S && zip -q -r /home/anatbr/students/noamshakedc/da4etc/talk_assets/dist/talk_assets_v3.zip talk_assets_v3)
cp talk_assets/dist/talk_assets_v3.zip "talk_assets/dist/talk_assets_v3_$(date +%d%b_%H%M).zip"
rm -rf $S
unzip -l talk_assets/dist/talk_assets_v3.zip | tail -1
