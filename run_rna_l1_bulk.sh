#!/usr/bin/env bash
# Build per-L1 RNA coverage count blocks (deeptools bamCoverage --binSize 25 semantics)
# for one of the 6 snRNA bulk merged BAMs.
# usage: run_rna_l1_bulk.sh AMY_MC [THREADS] [OUTROOT]
set -eo pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

GROUP=${1:?group like AMY_MC}
THREADS=${2:-6}
OUTROOT=${3:-/data2st1/junyi/output/rna1112/counts}
REG=${GROUP%%_*}                 # AMY / HPF / PFC
COND=${GROUP##*_}                # MC / MW
case "$REG" in
  AMY) DIR=/data2st2/junyi/output/sn0615/BULK_AMY ;;
  HPF) DIR=/data2st2/junyi/output/sn0615/BULK_HPF ;;
  PFC) DIR=/data2st2/junyi/output/sn0615/BULK_PFC ;;
  *) echo "unknown region $REG" >&2; exit 1 ;;
esac
BAM=$DIR/${REG}_${COND}.bam
D=/data2st2/junyi/output/sn0615/l1_barcodes
PROG=/home/junyichen/code/mmllm/rna_l1_coverage
PREFIX=$OUTROOT/${REG}_${COND}
L1S="Glut GABA Astrocyte Microglia Oligo OPC Vascular Epen Immune"

mkdir -p "$OUTROOT"
ARGS=()
for l1 in $L1S; do
  f=$D/${GROUP}_${l1}.txt
  [ -s "$f" ] || { echo "missing barcode file $f" >&2; exit 1; }
  ARGS+=(--l1 "$l1:$f")
done

echo "[$(date +%H:%M:%S)] group=$GROUP bam=$BAM threads=$THREADS out=$PREFIX"
{ samtools view -H "$BAM"; samtools view -@ "$THREADS" "$BAM"; } \
  | "$PROG" --prefix "$PREFIX" --bin 25 "${ARGS[@]}"
echo "[$(date +%H:%M:%S)] done $GROUP"
