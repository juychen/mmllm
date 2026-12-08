#!/bin/bash
# After every epoch, score the new snapshot on the CpG-island val windows so the
# island-side cost of genome-wide fine-tuning is measured on the *same* 9,520
# windows pool6 used.  pool6 itself is included in each call so the delta is
# paired inside one prepare_data() pass.
#
#   watch_sweep_epochs.sh <run scratch dir> <island meta> <tag> <cuda device>
OUT="$1"; META="$2"; TAG="$3"; DEV="${4:-cuda:2}"; SPL="${5:-val}"
SEEN="$OUT/sweep_seen.txt"; touch "$SEEN"
POOL6=/data1st1/junyi/output/mmllm/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm || exit 1

while true; do
  for f in "$OUT"/snapshots/epoch_*.pt; do
    [[ -s "$f" ]] || continue
    grep -qx "$f" "$SEEN" && continue
    sleep 180                                # let cp finish
    name=$(basename "$f" .pt)
    echo "[$(date)] scoring $name on $SPL" >> "$OUT/sweep_val.log"
    python -u eval_unified_suite.py \
      --meta "pool6=$META" \
      --run "pool6=$POOL6" \
      --run "${TAG}_${name}=$f" \
      --meta "${TAG}_${name}=$META" \
      --tasks hole50 \
      --split "$SPL" \
      --eval-mask-seed 2007 \
      --device "$DEV" \
      --out "$OUT/sweep_${SPL}_${name}.md" >> "$OUT/sweep_val.log" 2>&1
    echo "$f" >> "$SEEN"
  done
  sleep 240
done
