#!/bin/bash
# Fine-tune the pool6 mixed-width + whole-track model (mw + 0.1 dropout) on
# GSE279860 mouse cerebellum (Nanopore, mm10-lifted bedgraph 0-100).
#
# Same recipe as finetune_gse244251_celltype.sh so the numbers are comparable:
#   init      : pool6 pooled6_mbwhole_best_480822.pt (30 ep on 480,822 DMRs)
#   masking   : 15% hidden-CpG budget, widths drawn from 0/10/25/50/100 bp,
#               loss on every hidden forward C (hide_cpg)
#   extra     : whole-track loss (target 5hmc) + modality dropout 0.1 on 5mC/5hmC
#   ATAC/RNA  : zero bigWigs (dataset has none) -> drop-p 0.0, flat zero channel
#   eval      : the trainer's own +-50 bp hole protocol
#
# Usage:
#   SAMPLE=CBM_2_rep1 GPU=3 ./finetune_gse279860_mbwhole.sh
#   SAMPLE=CBM_2_rep1 GPU=3 NUM_EPOCHS=1 SAMPLE_SIZES=64 OUT_DIR=/tmp/smoke ./finetune_gse279860_mbwhole.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm || exit 1

D=/data1st1/junyi/methdata/GSE279860_finetune_input
SAMPLE="${SAMPLE:-CBM_2_rep1}"
SIZES="${SAMPLE_SIZES:-all}"
GPU="${GPU:-3}"
EP="${NUM_EPOCHS:-30}"
CKPT="${CKPT:-output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt}"
M5C="$D/${SAMPLE}_5mC_mm10.bedgraph.gz"
HM5C="$D/${SAMPLE}_5hmC_mm10.bedgraph.gz"
ZERO="$D/zero_ATAC_mm10.bw"
ZERO_RNA="$D/zero_RNA_mm10.bw"
DMR="$D/regions/cCRE_cpg.bed"
TESTBED="$D/regions/cpg_test.bed"
OUT_DIR="${OUT_DIR:-output/GSE279860_ft/${SAMPLE}_mbwhole_ft30ep}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse279860_${SAMPLE}_mbwhole_ft_${TS}.out"
mkdir -p "$OUT_DIR"

for f in "$M5C" "$HM5C" "$ZERO" "$ZERO_RNA" "$DMR" "$TESTBED" "$CKPT"; do
  [ -s "$f" ] || { echo "[error] missing $f" >&2; exit 1; }
done

echo "[$(date)] GSE279860 $SAMPLE FT (mbwhole) | init=$(basename $CKPT) | ep=$EP | GPU=$GPU" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="$GPU" python -u run_multiquery_pretraining.py \
  --sample-sizes "$SIZES" \
  --use-all-input-groups \
  --dmr-csv "$DMR" \
  --test-bed "$TESTBED" \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 \
  --mask-width-budget --mask-widths 0,10,25,50,100 \
  --mask-neighborhood-bp 50 --mask-mode cpg_forward \
  --train-loss-mask hide_cpg \
  --whole-track-loss --whole-track-target 5hmc \
  --drop-p-5mc 0.1 --drop-p-5hmc 0.1 --drop-p-atac 0.0 --drop-p-rna 0.0 --drop-p-seq 0.0 \
  --scheduler cosine --num-epochs "$EP" --learning-rate "${LR:-1e-4}" \
  --warmup-epochs 1 --warmup-start-factor 0.1 --scheduler-min-lr 1e-5 \
  --batch-size "${BATCH_SIZE:-32}" --gradient-accumulation-steps "${GRAD_ACCUM:-8}" \
  --num-workers "${NUM_WORKERS:-8}" --amp --no-export-test-h5ad \
  --init-from-checkpoint "$CKPT" --timestamp "$TS" \
  --m5c-bedgraph "$M5C" --hm5c-bedgraph "$HM5C" \
  --atac-bw "$ZERO" --rna-coverage-bw "$ZERO_RNA" \
  --output-csv "${OUT_DIR}/${TS}_gse279860_${SAMPLE}_mbwhole_results.csv" \
  --output-json "${OUT_DIR}/${TS}_gse279860_${SAMPLE}_mbwhole_results.json" \
  --best-checkpoint-path "${OUT_DIR}/${TS}_gse279860_${SAMPLE}_mbwhole_best_{sample_size}.pt" \
  --last-checkpoint-path "${OUT_DIR}/${TS}_gse279860_${SAMPLE}_mbwhole_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "[done] $LOG"
