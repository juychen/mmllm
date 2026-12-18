#!/bin/bash
# Genome-wide fine-tune from pool6: mixed-width budget mask + whole-track dropout,
# trained on 16 kb tiles that are NOT CpG islands (131,220 tiles on chr1-7,10-19),
# with chr8/9/X/Y held out as test. 5 epochs, low LR.
#
#   ARM=Q            : island:outside = 25:75,  dmr = mix25_2575.bed
#   ARM=G  (default) : genome-wide tiles,       dmr = genomewide_pool_plus_test.bed
#   ARM=C            : cCRE control (+5 ep on exactly the pool6 data/recipe)
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm || exit 1

ARM="${ARM:-M}"
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG_DIR="/home/junyichen/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/gwft_${ARM}_${TS}.out"

FASTA="/data2st1/junyi/ref/GRCm38.p6.genome.fa"
CKPT="${CKPT:-/data1st1/junyi/output/mmllm/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt}"
GW="/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03"

if [[ "$ARM" == "Q" ]]; then
  DMR="$GW/mix25_2575.bed"
  TEST_BED="--test-bed $GW/mix50_holdout.bed"
  OUT_DIR="${OUT_DIR:-output/ALL_GROUPS/mix25_island_outside/scratch3ep}"
elif [[ "$ARM" == "M" ]]; then
  DMR="$GW/mix50_5050.bed"
  TEST_BED="--test-bed $GW/mix50_holdout.bed"
  OUT_DIR="${OUT_DIR:-output/ALL_GROUPS/mix50_island_outside/scratch3ep}"
elif [[ "$ARM" == "R" ]]; then
  DMR="$GW/mix75_7525.bed"
  TEST_BED="--test-bed $GW/mix50_holdout.bed"
  OUT_DIR="${OUT_DIR:-output/ALL_GROUPS/mix75_island_outside/scratch3ep}"
elif [[ "$ARM" == "C" ]]; then
  DMR="/data2st1/junyi/generegion_vM23/cCRE_cpg.bed"
  TEST_BED=""
  OUT_DIR="${OUT_DIR:-output/ALL_GROUPS/cCRE_cpg_cCREft5ep/scratch5ep}"
else
  DMR="$GW/genomewide_pool_plus_test.bed"
  TEST_BED="--test-bed $GW/genomewide_test.bed"
  OUT_DIR="${OUT_DIR:-output/ALL_GROUPS/genomewide_ft_from_pool6/scratch5ep}"
fi

M5C=(
  /data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.m.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_AMY.CG.m.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MC_HIP.CG.m.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_HIP.CG.m.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MC_PFC.CG.m.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_PFC.CG.m.bedGraph.gz
)
HM5C=(
  /data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.h.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_AMY.CG.h.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MC_HIP.CG.h.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_HIP.CG.h.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MC_PFC.CG.h.bedGraph.gz
  /data2st1/junyi/output/llm0401/processed_meth/MW_PFC.CG.h.bedGraph.gz
)
ATAC=(
  /data1st1/junyi/methdata/atac/AMY_MC_track.bw
  /data1st1/junyi/methdata/atac/AMY_MW_track.bw
  /data1st1/junyi/methdata/atac/HIP_MC_track.bw
  /data1st1/junyi/methdata/atac/HIP_MW_track.bw
  /data1st1/junyi/methdata/atac/PFC_MC_track.bw
  /data1st1/junyi/methdata/atac/PFC_MW_track.bw
)
RNA=(
  /data2st1/junyi/output/sn0615/BULK_AMY/AMY_MC.bw
  /data2st1/junyi/output/sn0615/BULK_AMY/AMY_MW.bw
  /data2st1/junyi/output/sn0615/BULK_HIP/HIP_MC.bw
  /data2st1/junyi/output/sn0615/BULK_HIP/HIP_MW.bw
  /data2st1/junyi/output/sn0615/BULK_PFC/PFC_MC.bw
  /data2st1/junyi/output/sn0615/BULK_PFC/PFC_MW.bw
)

mkdir -p "$OUT_DIR"
for f in "$DMR" "$FASTA" "$CKPT" "${M5C[@]}" "${HM5C[@]}" "${ATAC[@]}" "${RNA[@]}"; do
  [[ -s "$f" ]] || { echo "[error] missing: $f" >&2; exit 1; }
done

echo "[$(date)] ARM=$ARM FT | init=$(basename $CKPT) | epochs=${NUM_EPOCHS:-5} | lr=${LR:-1e-4} | GPU=${GPU:-0} | log=$LOG" | tee -a "$LOG"
echo "[$(date)] dmr=$DMR test_bed=${TEST_BED:-auto_3way} out_dir=$OUT_DIR" | tee -a "$LOG"

CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u run_multiquery_pretraining.py \
  --sample-sizes "${SAMPLE_SIZES:-all}" \
  --use-all-input-groups \
  --dmr-csv "$DMR" \
  --genome-fasta "$FASTA" \
  $TEST_BED \
  --m5c-bedgraph "${M5C[@]}" \
  --hm5c-bedgraph "${HM5C[@]}" \
  --atac-bw "${ATAC[@]}" \
  --rna-coverage-bw "${RNA[@]}" \
  --target-length 16384 \
  --num-blocks 2 \
  --hidden-dim 64 \
  --fusion-type cross_hyena \
  --query-tracks 5mc 5hmc \
  --context-mode all-others \
  --mask-fraction 0.15 \
  --mask-neighborhood-bp 50 \
  --mask-width-budget \
  --mask-widths 0,10,25,50,100 \
  --mask-mode cpg_forward \
  --train-loss-mask hide_cpg \
  --whole-track-loss \
  --whole-track-target 5hmc \
  --drop-p-5mc 0.1 \
  --drop-p-5hmc 0.1 \
  --drop-p-atac 0.1 \
  --drop-p-rna 0.1 \
  --drop-p-seq 0.0 \
  --scheduler cosine \
  --num-epochs "${NUM_EPOCHS:-3}" \
  --learning-rate "${LR:-1e-4}" \
  --warmup-epochs 1 \
  --warmup-start-factor 0.1 \
  --scheduler-min-lr 1e-5 \
  --batch-size 32 \
  --gradient-accumulation-steps 8 \
  --num-workers "${NUM_WORKERS:-12}" \
  --patience 5 \
  --amp \
  --augment-reverse-complement \
  --init-from-checkpoint "$CKPT" \
  --timestamp "$TS" \
  --best-checkpoint-path "${OUT_DIR}/${TS}_${ARM}_gwft_best_{sample_size}.pt" \
  --last-checkpoint-path "${OUT_DIR}/${TS}_${ARM}_gwft_last_{sample_size}.pt" \
  --no-export-test-h5ad \
  --seed 7 \
  --output-csv "$OUT_DIR/${TS}_${ARM}_gwft_results.csv" \
  2>&1 | tee -a "$LOG"
