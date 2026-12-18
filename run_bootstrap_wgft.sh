#!/bin/bash
set -eo pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
cd /home/junyichen/code/mmllm
export CUDA_VISIBLE_DEVICES=0
GW=/home/junyichen/code/mmllm/deliverables/genomewide_2026-12-03
META=$GW/metas_pool6
POOL6=/home/junyichen/code/mmllm/output/multiquery_mm_best_480822.pt
G=/home/junyichen/code/mmllm/output/ALL_GROUPS/genomewide_ft_from_pool6/scratch5ep/2026-12-03-10-59-45_G_gwft_best_976554.pt
M=/home/junyichen/code/mmllm/output/ALL_GROUPS/mix50_island_outside/scratch3ep/2026-12-07-16-07-30_M_gwft_best_758436.pt

# island test (cCRE islands on holdout chroms, 7,412 windows x 6 groups)
python -u bootstrap_wgft_compare.py \
  --run "pool6=$POOL6" --run "G=$G" --run "M=$M" \
  --meta "pool6=$META/meta_ccre_test.json" --meta "G=$META/meta_ccre_test.json" --meta "M=$META/meta_ccre_test.json" \
  --split test --eval-mask-seed 2007 --hole-bp 50 --outdir "$GW/bootstrap_island"

# outside test (3,000 genome-wide tiles x 6 groups = 18,000 rows)
python -u bootstrap_wgft_compare.py \
  --run "pool6=$POOL6" --run "G=$G" --run "M=$M" \
  --meta "pool6=$META/meta_gw_sample.json" --meta "G=$META/meta_gw_sample.json" --meta "M=$META/meta_gw_sample.json" \
  --split test --eval-mask-seed 2007 --hole-bp 50 --outdir "$GW/bootstrap_outside"
