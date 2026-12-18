#!/bin/bash
# R arm pipeline: train island:outside = 75:25, then evaluate exactly like Q/M
# (island test 5 tasks, outside test, per-window dumps, frontier over all arms).
set -eo pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm
GW=/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03
META=$GW/metas_pool6
OUTDIR=output/ALL_GROUPS/mix75_island_outside/scratch3ep
TS_PIPE=$(date +%Y-%m-%d-%H-%M-%S)
PLOG=/home/junyichen/logs/mix75_pipeline_${TS_PIPE}.out

exec > >(tee -a "$PLOG") 2>&1
echo "[$(date)] pipeline start, log=$PLOG"

# ---- 0. wait for GPU 0 to have >= 40 GiB free -----------------------------
while :; do
  FREE=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i 2 | awk -F', ' '{print $1-$2}')
  [[ "$FREE" -ge 40000 ]] && break
  echo "[$(date)] GPU2 free=${FREE}MiB, waiting 10m"
  sleep 600
done
echo "[$(date)] GPU2 free=${FREE}MiB, launching train"

# ---- 1. train -------------------------------------------------------------
ARM=R GPU=2 NUM_EPOCHS=3 NUM_WORKERS=24 bash run_mix50.sh
CKPT=$(ls -t $OUTDIR/*_R_gwft_best_*.pt | head -1)
echo "[$(date)] trained: $CKPT"
test -s "$CKPT" || { echo "[error] no checkpoint"; exit 1; }

# ---- 2. island test (5 tasks) --------------------------------------------
export CUDA_VISIBLE_DEVICES=2
python -u eval_unified_suite.py \
  --run R_final="$CKPT" --meta R_final="$META/meta_ccre_test.json" \
  --tasks hole0,hole25,hole50,hole100,selftrack --split test --eval-mask-seed 2007 \
  --out "$GW/island_test_R_final.md"

# ---- 3. outside test -----------------------------------------------------
python -u eval_unified_suite.py \
  --run R_final="$CKPT" --meta R_final="$META/meta_gw_sample.json" \
  --tasks hole50 --split test --eval-mask-seed 2007 \
  --out "$GW/gwtest_sample_R_final.md"

# ---- 4. per-window dumps for the paired frontier -------------------------
python -u bootstrap_wgft_compare.py \
  --run "R=$CKPT" --meta "R=$META/meta_ccre_test.json" \
  --split test --eval-mask-seed 2007 --hole-bp 50 --outdir "$GW/bootstrap_island"
python -u bootstrap_wgft_compare.py \
  --run "R=$CKPT" --meta "R=$META/meta_gw_sample.json" \
  --split test --eval-mask-seed 2007 --hole-bp 50 --outdir "$GW/bootstrap_outside"

# ---- 5. frontier over the four arms -------------------------------------
python -u analyze_frontier.py --tags pool6,G,M,Q,R --out "$GW/wgft_frontier_2026-12-10.md"
echo "[$(date)] pipeline done"
