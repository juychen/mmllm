#!/bin/bash
# Fine-tune the pool6 mixed-width + whole-track model on GSE244251 neural cell types
# (mouse cortex, Nanopore, single-base 5mC/5hmC: Neuron / Astrocyte / Microglia).
#
# No paired ATAC/RNA in this dataset -> zero bigWig tracks with drop-p 0.0
# (the model always sees a flat zero channel, never a [MODALITY-MASK] token).
#
# Usage:  CELLTYPE=Neuron GPU=0 ./finetune_gse244251_celltype.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm || exit 1

D=/data1st1/junyi/methdata/GSE244251
CELLTYPE="${CELLTYPE:-Neuron}"
GPU="${GPU:-0}"
SIZES="${SAMPLE_SIZES:-all}"
EP="${NUM_EPOCHS:-30}"
CKPT="${CKPT:-output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt}"
M5C="$D/processed_data_tabix_scaled100/5mC_${CELLTYPE}_5mC.bedgraph.gz"
HM5C="$D/processed_data_tabix_scaled100/5hmC_${CELLTYPE}_5hmC.bedgraph.gz"
ZERO="$D/zero_track_mm10.bw"
DMR="/data2st1/junyi/generegion_vM23/cCRE_cpg.bed"
TESTBED="output/holdout_testchroms/cpg_test.bed"
OUT_DIR="${OUT_DIR:-output/GSE244251_ft/${CELLTYPE}_ft30ep}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse244251_${CELLTYPE}_ft_${TS}.out"
mkdir -p "$OUT_DIR"

for f in "$M5C" "$HM5C" "$ZERO" "$DMR" "$TESTBED" "$CKPT"; do
  [ -s "$f" ] || { echo "[error] missing $f" >&2; exit 1; }
done

echo "[$(date)] GSE244251 $CELLTYPE FT | init=$(basename $CKPT) | ep=$EP | GPU=$GPU" | tee -a "$LOG"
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
  --atac-bw "$ZERO" --rna-coverage-bw "$ZERO" \
  --output-csv "${OUT_DIR}/${TS}_gse244251_${CELLTYPE}_ft_results.csv" \
  --output-json "${OUT_DIR}/${TS}_gse244251_${CELLTYPE}_ft_results.json" \
  --best-checkpoint-path "${OUT_DIR}/${TS}_gse244251_${CELLTYPE}_ft_best_{sample_size}.pt" \
  --last-checkpoint-path "${OUT_DIR}/${TS}_gse244251_${CELLTYPE}_ft_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "[done] $LOG"
