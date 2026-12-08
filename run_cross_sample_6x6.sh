#!/usr/bin/env bash
# Zero-shot cross-sample evaluation of the six matched single-sample models.
# Rows = training sample; columns = target sample.
# Main test = single-site recovery; secondary = mixed-width and whole-track recovery.
set -o pipefail
cd /home/junyichen/code/mmllm || exit 1
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
set -u

OUT=deliverables/cross_sample_6x6_2026-12-08
mkdir -p "$OUT"
TARGETS=(AMY_MC AMY_MW HIP_MC HIP_MW PFC_MC PFC_MW)

declare -A CKPT META
CKPT[AMY_MC]=/data1st1/junyi/output/mmllm/AMY_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-16-13-49-39_mixedbudget_whole_scratch_best_80137.pt
META[AMY_MC]=/data1st1/junyi/output/mmllm/AMY_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-16-13-49-39_mixedbudget_whole_scratch_results.json
CKPT[AMY_MW]=/data1st1/junyi/output/mmllm/regions/AMY_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-30_region_mbwhole_best_80137.pt
META[AMY_MW]=/data1st1/junyi/output/mmllm/regions/AMY_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-30_region_mbwhole_results.json
CKPT[HIP_MC]=/data1st1/junyi/output/mmllm/regions/HIP_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-33_region_mbwhole_best_80137.pt
META[HIP_MC]=/data1st1/junyi/output/mmllm/regions/HIP_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-33_region_mbwhole_results.json
CKPT[HIP_MW]=/data1st1/junyi/output/mmllm/regions/HIP_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-36_region_mbwhole_best_80137.pt
META[HIP_MW]=/data1st1/junyi/output/mmllm/regions/HIP_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-36_region_mbwhole_results.json
CKPT[PFC_MC]=/data1st1/junyi/output/mmllm/regions/PFC_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-39_region_mbwhole_best_80137.pt
META[PFC_MC]=/data1st1/junyi/output/mmllm/regions/PFC_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-39_region_mbwhole_results.json
CKPT[PFC_MW]=/data1st1/junyi/output/mmllm/regions/PFC_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-42_region_mbwhole_best_80137.pt
META[PFC_MW]=/data1st1/junyi/output/mmllm/regions/PFC_MW/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-24-09-43-42_region_mbwhole_results.json

run_one() {
  local target=$1 gpu=$2
  local args=()
  # Target metadata supplies one shared loader/truth; model metadata supplies
  # only architecture/checkpoint information. Every model sees the same masks.
  local s
  for s in "${TARGETS[@]}"; do
    args+=(--run "$s=${CKPT[$s]}" --meta "$s=${META[$s]}")
  done
  echo "[$(date '+%F %T')] START target=$target gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 \
    python -u eval_cross_sample_tasks.py \
      --target "$target" --target-meta "${META[$target]}" "${args[@]}" \
      --eval-mask-seed 2007 --device cuda:0 \
      --out "$OUT/target_${target}.jsonl" \
      > "$OUT/target_${target}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] DONE target=$target gpu=$gpu rc=$rc"
  return "$rc"
}

# Four free GPUs; run the remaining two as a second batch to avoid sharing with
# the genome-wide training on GPU0 or other users' jobs on GPUs4-6.
run_one AMY_MC 1 & p1=$!
run_one AMY_MW 2 & p2=$!
run_one HIP_MC 3 & p3=$!
run_one HIP_MW 7 & p4=$!
rc=0
for p in "$p1" "$p2" "$p3" "$p4"; do wait "$p" || rc=1; done
run_one PFC_MC 1 & p5=$!
run_one PFC_MW 2 & p6=$!
for p in "$p5" "$p6"; do wait "$p" || rc=1; done

python summarize_cross_sample_6x6.py --indir "$OUT" || rc=1
echo "[$(date '+%F %T')] MATRIX COMPLETE rc=$rc"
exit "$rc"
