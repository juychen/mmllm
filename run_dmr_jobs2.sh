#!/bin/bash
# Usage: run_dmr_jobs2.sh BRAIN COND HEAD GPU [LIMIT]
set +u
BRAIN=$1; COND=$2; HEAD=$3; GPU=$4; LIM=$5
case "${BRAIN}_${COND}" in
  AMY_MC) G=0;; AMY_MW) G=1;; HIP_MC) G=2;; HIP_MW) G=3;; PFC_MC) G=4;; PFC_MW) G=5;; *) echo bad; exit 0;;
esac
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
OUT="output/dmr_shapley_grp/${BRAIN}_${COND}"
LOG="/home/junyichen/logs/dmr_grp_${BRAIN}_${COND}_${HEAD}.log"
mkdir -p "$OUT"
EXTRA="--limit 200000"
if [ -n "$LIM" ]; then EXTRA="--limit $LIM"; fi
python -u xai_dmr_shapley.py \
  --checkpoint output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt \
  --results-json output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/pool6_mbwhole_stub.json \
  --dmr-bed "/data1st1/junyi/output/mmllm/dmr_16kb_bins/${BRAIN}.16kb_sites.bed" \
  --head "$HEAD" --players seq,other,atac,rna --absence permute \
  --window-bp 250 --control-per-window --control-bp 500 --control-min-cpg 2 \
  --splits train,val,test --batch-size 4 --num-workers 2 \
  --device "cuda:$GPU" --input-group $G --out-dir "$OUT" $EXTRA >> "$LOG" 2>&1
echo "rc=$? $BRAIN $COND $HEAD" >> "$LOG"
