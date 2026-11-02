#!/bin/bash
#SBATCH --job-name=diag_wf2tab
#SBATCH --partition=cpu-killable
#SBATCH --time=0:10:00
#SBATCH --mem=1G
#SBATCH --output=logs/diag_wf2tab_%j.out
echo "HOST=$(hostname)"; id
DST=/home/anatbr/dataset/wf_2tab
ls -ld $DST
echo "--- try touch inside dst ---"
touch $DST/.probe && echo "TOUCH OK" && rm $DST/.probe || echo "TOUCH FAIL"
echo "--- try small cp ---"
head -c 1000000 /home/anatbr/students/noamshakedc/datasets/wf_2tab/closed_2tab.npz > /tmp/small.bin
cp /tmp/small.bin $DST/.probe2 && echo "CP OK" && rm $DST/.probe2 || echo "CP FAIL"
rm -f /tmp/small.bin
