#!/bin/bash
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm || exit 1
M5C="/data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.m.bedGraph.gz"
HM5C="/data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.h.bedGraph.gz"
ATAC="/data1st1/junyi/methdata/atac/AMY_MC_track.bw"
RNA="/data2st1/junyi/output/sn0615/BULK_AMY/AMY_MC.bw"
DMR="/data2st1/junyi/generegion_vM23/cCRE_cpg.bed"
TESTBED="output/holdout_testchroms/cpg_test.bed"
ARM="${ARM:?set ARM=base|seq|seq_atac}"
case "$ARM" in
  base)     D="--drop-p-atac 1.0 --drop-p-rna 1.0 --drop-p-seq 1.0";;
  seq)      D="--drop-p-atac 1.0 --drop-p-rna 1.0 --drop-p-seq 0.0";;
  seq_atac) D="--drop-p-atac 0.0 --drop-p-rna 1.0 --drop-p-seq 0.0";;
  *) echo "bad ARM"; exit 1;;
esac
OUT_DIR="${OUT_DIR:-output/AMY_MC/ablation_${ARM}}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/ablation_${ARM}_${TS}.out"
mkdir -p "$OUT_DIR" /home/junyichen/logs
echo "[$(date)] ablation ARM=${ARM} | $D | GPU=${GPU:-0}" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u run_multiquery_pretraining.py \
  --sample-sizes all --use-all-input-groups --dmr-csv "$DMR" --test-bed "$TESTBED" \
  --target-length 16384 --num-blocks 2 --hidden-dim 64 --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc --context-mode all-others \
  --mask-fraction 0.15 --mask-neighborhood-bp 0 --mask-mode cpg_forward \
  $D --scheduler cosine --num-epochs "${NUM_EPOCHS:-30}" --learning-rate 1e-3 \
  --warmup-epochs 0 --batch-size 32 --gradient-accumulation-steps 8 --num-workers 8 \
  --scheduler-patience 10 --patience 10 --amp --augment-reverse-complement \
  --no-export-test-h5ad --timestamp "$TS" --scheduler-min-lr 1e-5 \
  --m5c-bedgraph "$M5C" --hm5c-bedgraph "$HM5C" --atac-bw "$ATAC" --rna-coverage-bw "$RNA" \
  --output-csv "${OUT_DIR}/${TS}_ablation_${ARM}_results.csv" \
  --output-json "${OUT_DIR}/${TS}_ablation_${ARM}_results.json" \
  --best-checkpoint-path "${OUT_DIR}/${TS}_ablation_${ARM}_best_{sample_size}.pt" \
  --last-checkpoint-path "${OUT_DIR}/${TS}_ablation_${ARM}_last_{sample_size}.pt" \
  2>&1 | tee -a "$LOG"
echo "[done] $LOG"
