#!/bin/bash
# GSE166423 (mouse Purkinje) on the FINAL recipe: pool6 mbwhole init + mixed-width
# 15% budget masking + whole-track 5hmC loss, so P0 / P7 / Adult share one recipe
# and stay comparable with the GSE212634 OC/ON runs.
# Differences from finetune_gse166423.sh (old 11-02 recipe): mbwhole init instead
# of AMY_MC cCRE 80137, mixed widths instead of fixed +/-50 bp, ATAC drop 0.1
# (pretraining value) instead of 0.2, no RNA (zero track, drop 0.0).
# Usage: SAMPLE=P0 GPU=7 ./finetune_gse166423_mbwhole.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
cd /home/junyichen/code/mmllm || exit 1
DATA="${DATA:-/data1st1/junyi/methdata/GSE166423_finetune_input}"
SAMPLE="${SAMPLE:-P0}"
# Guard: Adult was launched on its own GPU (see .adult_running_elsewhere), so the
# P0 -> P7 series must skip its Adult step instead of repeating it.
if [[ "${SAMPLE}" == "Adult" && -f /home/junyichen/code/mmllm/.adult_running_elsewhere ]]; then
  echo "[skip] Adult is already running outside this series (marker present)"
  exit 0
fi
M5C="$DATA/Purkinje_${SAMPLE}_5mC_scaled100.bw"
HM5C="$DATA/Purkinje_${SAMPLE}_5hmC_scaled100.bw"
ATAC="$DATA/Purkinje_${SAMPLE}_ATAC.bw"
ZERO="$DATA/zero_RNA_mm10.bw"
FASTA="/data2st1/junyi/ref/GRCm38.p6.genome.fa"
DMR="$DATA/regions/cCRE_cpg.bed"
TESTBED="$DATA/regions/cpg_test.bed"
CKPT="${CKPT:-/data1st1/junyi/output/mmllm/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt}"
OUT_DIR="${OUT_DIR:-output/GSE166423_mbwhole_ft/${SAMPLE}_ft30ep}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse166423_mbwhole_ft_${SAMPLE}_${TS}.out"
mkdir -p "$OUT_DIR"
for f in "$M5C" "$HM5C" "$ATAC" "$ZERO" "$DMR" "$TESTBED" "$CKPT"; do
  [[ -s "$f" ]] || { echo "[error] missing: $f" >&2; exit 1; }
done
echo "[$(date)] FT $SAMPLE (GSE166423, mouse Purkinje, FINAL recipe) | init=pool6_mbwhole | gpu=${GPU:-7} | epochs=${NUM_EPOCHS:-30}" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="${GPU:-7}" python -u run_multiquery_pretraining.py \
  --sample-sizes "${SAMPLE_SIZES:-80137}" --use-all-input-groups \
  --dmr-csv "$DMR" --test-bed "$TESTBED" --genome-fasta "$FASTA" \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 --mask-width-budget --mask-widths 0,10,25,50,100 --ignore-zero-targets \
  --mask-neighborhood-bp 50 --mask-mode cpg_forward --train-loss-mask hide_cpg \
  --whole-track-loss --whole-track-target 5hmc \
  --drop-p-5mc 0.1 --drop-p-5hmc 0.1 --drop-p-atac 0.1 --drop-p-rna 0.0 --drop-p-seq 0.0 \
  --m5c-bedgraph "$M5C" --hm5c-bedgraph "$HM5C" \
  --atac-bw "$ATAC" --rna-coverage-bw "$ZERO" \
  --scheduler cosine --num-epochs "${NUM_EPOCHS:-30}" --learning-rate "${LR:-1e-4}" \
  --warmup-epochs 1 --warmup-start-factor 0.1 \
  --batch-size "${BATCH_SIZE:-32}" --num-workers "${NUM_WORKERS:-8}" \
  --init-from-checkpoint "$CKPT" \
  --output-csv "$OUT_DIR/${TS}_${SAMPLE}_ft_results.csv" \
  --output-json "$OUT_DIR/${TS}_${SAMPLE}_ft_results.json" \
  --best-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_best_{sample_size}.pt" \
  --last-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "rc=$? $SAMPLE" | tee -a "$LOG"
