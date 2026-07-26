#!/bin/bash
#SBATCH --job-name=move_wftemp
#SBATCH --partition=cpu-killable
#SBATCH --time=1:00:00
#SBATCH --mem=2G
#SBATCH --output=logs/move_wftemp_%j.out
set -e
SRC=/home/anatbr/students/noamshakedc/datasets/wf_temporal_dl
DST=/home/anatbr/dataset/wf_temporal
mkdir -p $DST
# copy the tarball + extracted TemporalDrift dir, verify, then delete local
cp -p $SRC/TemporalDrift.tar.gz $DST/TemporalDrift.tar.gz
[ "$(stat -c%s $SRC/TemporalDrift.tar.gz)" = "$(stat -c%s $DST/TemporalDrift.tar.gz)" ] && rm $SRC/TemporalDrift.tar.gz && echo "tarball ok"
mkdir -p $DST/TemporalDrift
for f in train valid day14 day30 day90 day150 day270; do
  cp -p $SRC/TemporalDrift/$f.npz $DST/TemporalDrift/$f.npz
  s1=$(stat -c%s $SRC/TemporalDrift/$f.npz); s2=$(stat -c%s $DST/TemporalDrift/$f.npz)
  if [ "$s1" = "$s2" ]; then echo "ok $f ($s2)"; rm $SRC/TemporalDrift/$f.npz; else echo "MISMATCH $f"; exit 1; fi
done
rmdir $SRC/TemporalDrift
ls -la $DST/TemporalDrift
rmdir $SRC && ln -s $DST $SRC && echo "symlinked $SRC -> $DST"
