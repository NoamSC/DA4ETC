#!/bin/bash
#SBATCH --job-name=anat_b1dl
#SBATCH --output=results/anatomy/logs/%x-%j.out
#SBATCH --error=results/anatomy/logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
# Phase B1: download CESNET-QUICEXT-25 monthly zips from Zenodo (record 17249078), resumable,
# md5-verified against the Zenodo API. Re-running skips verified files. Data are untrusted:
# stored in their own directory, never executed.
cd /home/anatbr/students/noamshakedc/da4etc
D=/home/anatbr/dataset/CESNET-QUICEXT-25/raw
mkdir -p $D
curl -s -m 60 https://zenodo.org/api/records/17249078 > $D/../zenodo_record.json || exit 1
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
$PY -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
for f in d['files']: print(f['key'], f['size'], f['checksum'].split(':')[1])
" $D/../zenodo_record.json > $D/../files.tsv
while read -r KEY SIZE MD5; do
  F=$D/$KEY
  if [ -f "$F.ok" ]; then echo "skip $KEY (verified)"; continue; fi
  for TRY in 1 2 3 4 5; do
    curl -s -L -C - --retry 3 -o "$F" "https://zenodo.org/records/17249078/files/$KEY?download=1"
    GOT=$(stat -c %s "$F" 2>/dev/null || echo 0)
    if [ "$GOT" = "$SIZE" ]; then break; fi
    echo "size mismatch $KEY $GOT/$SIZE try $TRY"; sleep $((TRY*10))
  done
  SUM=$(md5sum "$F" | awk '{print $1}')
  if [ "$SUM" = "$MD5" ]; then touch "$F.ok"; echo "ok $KEY $SIZE"; else echo "MD5 FAIL $KEY"; fi
done < $D/../files.tsv
ls -la $D | tail -n 30
