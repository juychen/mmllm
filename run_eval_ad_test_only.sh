#!/bin/bash
set +u
source /home/junyichen/anaconda3/etc/profile.d/conda.sh; conda activate evo2
cd /home/junyichen/code/mmllm || exit 1
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/gse46710_testonly_${TS}.out"
CUDA_VISIBLE_DEVICES=3 python -u eval_ad_test_only.py 2>&1 | tee -a "$LOG"
echo "rc=$?" | tee -a "$LOG"
