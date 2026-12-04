#!/bin/bash
# Queue: wait for the AMY pool6 DMR-Shapley jobs, then run HIP and PFC with the
# same pool6 checkpoint (one model covers all six groups).
set +u
cd /home/junyichen/code/mmllm
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

CK=output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt
JS=output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/pool6_mbwhole_stub.json
BED=/data1st1/junyi/output/mmllm/dmr_16kb_bins

while pgrep -f "xai_dmr_shapley.py.*dmr_16kb_bins/AMY" > /dev/null; do
  sleep 180
done

for B in HIP PFC; do
  for H in 5hmc:6 5mc:7; do
    HEAD=${H%%:*}; G=${H##*:}
    setsid nohup python -u xai_dmr_shapley.py --checkpoint "$CK" --results-json "$JS" \
      --dmr-bed "$BED/$B.16kb_sites.bed" --head "$HEAD" --limit 200000 \
      --batch-size 8 --num-workers 2 --device "cuda:$G" \
      --out-dir "output/dmr_shapley_pool6/$B" \
      > "/home/junyichen/logs/dmr_pool6_${B}_${HEAD}.log" 2>&1 < /dev/null &
    echo "launched $B $HEAD gpu$G pid $!"
    sleep 30
  done
done
echo "queue done"
