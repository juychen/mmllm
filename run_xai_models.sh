#!/usr/bin/env bash
cd /home/junyichen/code/mmllm
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

OUT=output/xai_models_2026-11-20
mkdir -p "$OUT" logs

B0=output/AMY_MC/cCRE_cpg/2026-11-04-13-28-36_multiquery_2heads_cpgpair_bp0_lossc_drop0.1_100ep
BB=output/AMY_MC/cCRE_cpg_budget50/scratch100ep/2026-11-10-14-52-46_budget50_scratch
BA=output/AMY_MC/cCRE_cpg_mixedbudget/scratch100ep/2026-11-10-14-52-41_mixedbudget_scratch
BW=output/AMY_MC/cCRE_cpg_wholedrop/scratch100ep/2026-11-13-16-51-36_wholedrop_scratch
BM=output/AMY_MC/cCRE_cpg_mixedbudget_whole/scratch100ep/2026-11-16-13-49-39_mixedbudget_whole_scratch

run_one () {
  local gpu=$1 tag=$2 ck=$3 js=$4 sch=$5 bp=$6 head=$7
  CUDA_VISIBLE_DEVICES=$gpu python -u run_xai_modality_shapley.py shapley \
      --checkpoint "$ck" --results-json "$js" --device cuda:0 \
      --split test --region-bed output/dmr_with_sequences.bed \
      --mask-scheme "$sch" --mask-neighborhood-bp "$bp" \
      --head "$head" --absence donor --bootstrap 2000 \
      --out-dir "$OUT/$tag" --tag "$tag" \
      > "logs/xai_${tag}_2026-11-20.out" 2>&1
}

pids=()
launch () { run_one "$@" & pids+=($!); }

launch 2 bp0_5hmc "${B0}_best_80137.pt" "${B0}_results.json" pair 0  5hmc
launch 2 bp0_5mc  "${B0}_best_80137.pt" "${B0}_results.json" pair 0  5mc
launch 2 B_5hmc   "${BB}_best_80137.pt" "${BB}_results.json" pair 50 5hmc
launch 2 B_5mc    "${BB}_best_80137.pt" "${BB}_results.json" pair 50 5mc
launch 6 A_5hmc   "${BA}_best_80137.pt" "${BA}_results.json" pair 50 5hmc
launch 6 A_5mc    "${BA}_best_80137.pt" "${BA}_results.json" pair 50 5mc
launch 6 W_5hmc   "${BW}_best_80137.pt" "${BW}_results.json" pair 0  5hmc
launch 6 W_5mc    "${BW}_best_80137.pt" "${BW}_results.json" pair 0  5mc
launch 7 M_5hmc   "${BM}_best_80137.pt" "${BA}_results.json" pair 50 5hmc
launch 7 M_5mc    "${BM}_best_80137.pt" "${BA}_results.json" pair 50 5mc

echo "launched ${#pids[@]} jobs"
for p in "${pids[@]}"; do wait "$p"; done
echo "ALL DONE"