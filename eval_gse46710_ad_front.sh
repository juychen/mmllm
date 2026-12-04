#!/bin/bash
# Evaluate an existing GSE46710 AD frontal-cortex best checkpoint on the held-out test split.
# --num-epochs 0 => training loop skipped, test runs on the --init-from-checkpoint weights
# (run_multiquery_pretraining.py:812 loop, :990 best-state reload is skipped when best_state is None).
# Usage: GPU=3 ./eval_gse46710_ad_front.sh
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
cd /home/junyichen/code/mmllm || exit 1

DATA="/data1st1/junyi/methdata/GSE46710_mmllm_input"
SAMPLE="Ad_Front"
CKPT="${CKPT:-output/GSE46710_mbwhole_hg19/Ad_Front_ft30ep/2026-12-02-12-53-39_Ad_Front_best_80000.pt}"
OUT_DIR="output/GSE46710_mbwhole_hg19/${SAMPLE}_evaltest"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse46710_evaltest_${TS}.out"
mkdir -p "$OUT_DIR"
echo "[$(date)] EVAL-ONLY $SAMPLE | ckpt=$CKPT | gpu=${GPU:-3}" | tee -a "$LOG"

CUDA_VISIBLE_DEVICES="${GPU:-3}" python -u run_multiquery_pretraining.py \
  --sample-sizes all --use-all-input-groups \
  --dmr-csv "$DATA/CpGwin_hg19.bed" --test-bed "$DATA/CpGwin_hg19_test.bed" \
  --genome-fasta /data2st1/junyi/ref/hg19.chr.fa \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 --mask-width-budget --mask-widths 0,10,25,50,100 --ignore-zero-targets \
  --mask-neighborhood-bp 50 --mask-mode cpg_forward --train-loss-mask hide_cpg \
  --whole-track-loss --whole-track-target 5hmc \
  --drop-p-5mc 0.1 --drop-p-5hmc 0.1 --drop-p-atac 0.0 --drop-p-rna 0.0 --drop-p-seq 0.0 \
  --m5c-bedgraph "$DATA/${SAMPLE}_5mC.bedgraph.gz" --hm5c-bedgraph "$DATA/${SAMPLE}_5hmC.bedgraph.gz" \
  --atac-bw "$DATA/zero_hg19.bw" --rna-coverage-bw "$DATA/zero_hg19.bw" \
  --scheduler cosine --num-epochs 0 --learning-rate 1e-4 \
  --warmup-epochs 0 --warmup-start-factor 0.1 \
  --batch-size 32 \
  --init-from-checkpoint "$CKPT" \
  --no-export-test-h5ad \
  --output-csv "$OUT_DIR/${TS}_${SAMPLE}_ft_results.csv" \
  --output-json "$OUT_DIR/${TS}_${SAMPLE}_ft_results.json" \
  --best-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_best_{sample_size}.pt" \
  --last-checkpoint-path "$OUT_DIR/${TS}_${SAMPLE}_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "rc=$? $SAMPLE" | tee -a "$LOG"
