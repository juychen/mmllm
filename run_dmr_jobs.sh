#!/bin/bash
# DMR-Shapley runner with restart-on-failure, one job per GPU.
# Usage: run_dmr_jobs.sh BRAIN HEAD GPU [MAX_RETRY]
set +u
cd /home/junyichen/code/mmllm
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

BRAIN=$1; HEAD=$2; GPU=$3; MAXRETRY=${4:-4}
CK=output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt
JS=output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/pool6_mbwhole_stub.json
OUT=output/dmr_shapley_pool6/$BRAIN
LOG=/home/junyichen/logs/dmr_pool6_${BRAIN}_${HEAD}.log
mkdir -p "$OUT"

for attempt in $(seq 1 "$MAXRETRY"); do
  echo "[runner] attempt $attempt $(date '+%F %T') brain=$BRAIN head=$HEAD gpu=$GPU" >> "$LOG.runner"
  python -u xai_dmr_shapley.py \
    --checkpoint "$CK" --results-json "$JS" \
    --dmr-bed "/data1st1/junyi/output/mmllm/dmr_16kb_bins/${BRAIN}.16kb_sites.bed" \
    --head "$HEAD" --limit 200000 --batch-size 8 --num-workers 2 \
    --control-per-window \
    --device "cuda:$GPU" --out-dir "$OUT" >> "$LOG" 2>&1
  rc=$?
  echo "[runner] exit rc=$rc $(date '+%F %T')" >> "$LOG.runner"
  if [ "$rc" -eq 0 ]; then break; fi
  sleep 60
done
