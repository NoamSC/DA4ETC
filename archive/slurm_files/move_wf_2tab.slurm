#!/bin/bash
#SBATCH --job-name=move_wf2tab
#SBATCH --partition=cpu-killable
#SBATCH --time=1:00:00
#SBATCH --mem=2G
#SBATCH --output=logs/move_wf2tab_%j.out
set -e
SRC=/home/anatbr/students/noamshakedc/datasets/wf_2tab
DST=/home/anatbr/dataset/wf_2tab
for f in closed_2tab.npz open_2tab.npz closed_2tab.npz.zip open_2tab.npz.zip; do
  cp -p $SRC/$f $DST/$f
  s1=$(stat -c%s $SRC/$f); s2=$(stat -c%s $DST/$f)
  if [ "$s1" = "$s2" ]; then echo "copied+verified $f ($s2 bytes)"; rm $SRC/$f; else echo "SIZE MISMATCH $f: $s1 vs $s2"; exit 1; fi
done
ls -la $DST
rmdir $SRC && ln -s $DST $SRC && echo "symlinked $SRC -> $DST"
