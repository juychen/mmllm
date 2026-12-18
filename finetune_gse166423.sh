#!/bin/bash
# Fine-tune the same recipe as the GSE166423 Adult run (log: 2026-11-02) on one
# Purkinje sample, so P0 / P7 / Adult sit on one internally comparable series.
# Mouse (GRCm38), cCRE+cpg regions, ATAC as context, RNA masked out (drop 1.0).
# Usage: SAMPLE=P0 GPU=7 ./finetune_gse166423.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
cd /home/junyichen/code/mmllm || exit 1
DATA="${DATA:-/data1st1/junyi/methdata/GSE166423_finetune_input}"
SAMPLE="${SAMPLE:-P0}"
M5C="$DATA/Purkinje_${SAMPLE}_5mC_scaled100.bw"
HM5C="$DATA/Purkinje_${SAMPLE}_5hmC_scaled100.bw"
ATAC="$DATA/Purkinje_${SAMPLE}_ATAC.bw"
RNA="$DATA/zero_RNA_mm10.bw"
FASTA="/data2st1/junyi/ref/GRCm38.p6.genome.fa"
DMR="$DATA/regions/cCRE_cpg.bed"
TESTBED="$DATA/regions/cpg_test.bed"
CKPT="${CKPT:-output/AMY_MC/cCRE_cpg/2026-10-20-13-31-30_multiquery_pretrain_ctxall-others_s0.0_a0.2_r0.2_best_80137.pt}"
OUT_DIR="${OUT_DIR:-output/GSE166423_finetune/${SAMPLE}_ft30ep}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse166423_ft_${SAMPLE}_${TS}.out"
mkdir -p "$OUT_DIR"
for f in "$M5C" "$HM5C" "$ATAC" "$RNA" "$DMR" "$TESTBED" "$CKPT"; do
  [[ -s "$f" ]] || { echo "[error] missing: $f" >&2; exit 1; }
done
echo "[$(date)] FT $SAMPLE (GSE166423, mouse Purkinje) | init=AMY_MC_cCRE_80137 | gpu=${GPU:-7} | epochs=${NUM_EPOCHS:-30}" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="${GPU:-7}" python -u run_multiquery_pretraining.py \
  --sample-sizes "${SAMPLE_SIZES:-80137}" --use-all-input-groups \
  --dmr-csv "$DMR" --test-bed "$TESTBED" --genome-fasta "$FASTA" \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 --mask-neighborhood-bp 50 --mask-mode cpg_forward \
  --drop-p-5mc 0.0 --drop-p-5hmc 0.0 --drop-p-atac 0.2 --drop-p-rna 1.0 --drop-p-seq 0.0 \
  --m5c-bedgraph "$M5C" --hm5c-bedgraph "$HM5C" \
  --atac-bw "$ATAC" --rna-coverage-bw "$RNA" \
  --scheduler cosine --num-epochs "${NUM_EPOCHS:-30}" --learning-rate "${LR:-1e-4}" \
  --warmup-epochs 1 --warmup-start-factor 0.1 \
  --gradient-accumulation-steps 8 --batch-size "${BATCH_SIZE:-32}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --init-from-checkpoint "$CKPT" \
  --output-csv "$OUT_DIR/${TS}_${SAMPLE}_ft_results.csv" \
  --output-json "$OUT_DIR/${TS}_${SAMPLE}_ft_results.json" \
  --best-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_best_{sample_size}.pt" \
  --last-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "rc=$? $SAMPLE" | tee -a "$LOG"
