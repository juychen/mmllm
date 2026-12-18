#!/bin/bash
set -eo pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm
GW=/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03
export CUDA_VISIBLE_DEVICES=3
python -u eval_unified_suite.py \
  --run M_final=/home/junyichen/code/mmllm/output/ALL_GROUPS/mix50_island_outside/scratch3ep/2026-12-07-16-07-30_M_gwft_best_758436.pt \
  --meta M_final=$GW/metas_pool6/meta_ccre_test.json \
  --tasks hole0,hole25 --split test --eval-mask-seed 2007 \
  --out $GW/island_test_M_final_narrow.md
