#!/bin/bash
set -eo pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm
CKPT=/home/junyichen/code/mmllm/output/ALL_GROUPS/mix50_island_outside/scratch3ep/2026-12-07-16-07-30_M_gwft_best_758436.pt
META=/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03/metas_pool6
OUT=/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03
export CUDA_VISIBLE_DEVICES=0
python -u eval_unified_suite.py \
  --run M_final="$CKPT" --meta M_final="$META/meta_ccre_test.json" \
  --tasks hole50,hole100,selftrack --split test --eval-mask-seed 2007 \
  --out "$OUT/island_test_M_final.md"
python -u eval_unified_suite.py \
  --run M_final="$CKPT" --meta M_final="$META/meta_gw_sample.json" \
  --tasks hole50 --split test --eval-mask-seed 2007 \
  --out "$OUT/gwtest_sample_M_final.md"
