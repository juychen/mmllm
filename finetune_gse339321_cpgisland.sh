#!/bin/bash
# Fine-tune pool6 mbwhole on one GSE339321 human PFC nuclei sample (hg38, human CpG islands, 5mC+5hmC, zero ATAC/RNA).
# Usage: SAMPLE=GSM9893446_sample_1065_GABA GPU=3 BATCH_SIZE=8 GRAD_ACCUM=4 ./finetune_gse339321_cpgisland.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
cd /home/junyichen/code/mmllm || exit 1
DATA="${DATA:-/data5/junyi/methdata/GSE339321_mmllm_input}"
HUMAN="/data1st1/junyi/methdata/GSE166423_finetune_input"
SAMPLE="${SAMPLE:?set SAMPLE}"
M5C="$DATA/${SAMPLE}_5mC.bedgraph.gz"; HM5C="$DATA/${SAMPLE}_5hmC.bedgraph.gz"
ATAC="$HUMAN/zero_hg38.bw"; RNA="$HUMAN/zero_hg38.bw"
FASTA="/data5/junyi/ref/hg38.chr.fa"
TESTBED="$DATA/regions/hg38_cpgisland_test.bed"
DMR="$DATA/regions/hg38_cpgisland_train.bed"
CKPT="${CKPT:-output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt}"
OUT_DIR="${OUT_DIR:-output/GSE339321_cpgisland/${SAMPLE}_ft30ep}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse339321_ft_${SAMPLE}_${TS}.out"
mkdir -p "$OUT_DIR"
for f in "$M5C" "$HM5C" "$ATAC" "$RNA" "$DMR" "$TESTBED" "$CKPT"; do
  [[ -s "$f" ]] || { echo "[error] missing: $f" >&2; exit 1; }
done
echo "[$(date)] FT $SAMPLE | init=pool6_mbwhole | gpu=${GPU:-0} | epochs=${NUM_EPOCHS:-30} | batch=${BATCH_SIZE:-8} accum=${GRAD_ACCUM:-4} | human fa + hg38 CpG islands" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u run_multiquery_pretraining.py \
  --sample-sizes "${SAMPLE_SIZES:-all}" --use-all-input-groups \
  --dmr-csv "$DMR" --test-bed "$TESTBED" --genome-fasta "$FASTA" \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 --mask-width-budget --mask-widths 0,10,25,50,100 --ignore-zero-targets \
  --mask-neighborhood-bp 50 --mask-mode cpg_forward --train-loss-mask hide_cpg \
  --whole-track-loss --whole-track-target 5hmc \
  --drop-p-5mc 0.1 --drop-p-5hmc 0.1 --drop-p-atac 0.0 --drop-p-rna 0.0 --drop-p-seq 0.0 \
  --m5c-bedgraph "$M5C" --hm5c-bedgraph "$HM5C" \
  --atac-bw "$ATAC" --rna-coverage-bw "$RNA" \
  --scheduler cosine --num-epochs "${NUM_EPOCHS:-30}" --learning-rate "${LR:-1e-4}" \
  --warmup-epochs 1 --warmup-start-factor 0.1 \
  --batch-size "${BATCH_SIZE:-8}" --gradient-accumulation-steps "${GRAD_ACCUM:-4}" \
  --amp \
  --init-from-checkpoint "$CKPT" \
  --output-csv "$OUT_DIR/${TS}_${SAMPLE}_ft_results.csv" \
  --output-json "$OUT_DIR/${TS}_${SAMPLE}_ft_results.json" \
  --best-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_best_{sample_size}.pt" \
  --last-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "rc=$? $SAMPLE" | tee -a "$LOG"
