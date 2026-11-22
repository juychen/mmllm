#!/usr/bin/env bash
set -u
cd /home/junyichen/code/mmllm
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
OUT=deliverables/external_zs_2026-11-17
run244 () {  # hole gpu tag [selftrack]
  local extra=""
  [ "${4:-}" != "" ] && extra="--selftrack $4"
  timeout 2400 $PY eval_gse244251_zeroshot.py --max-windows 300 --hole-width "$1" --device "$2" $extra \
     --out-dir "$OUT/gse244251/$3" > "$OUT/log_244251_$3.txt" 2>&1
  echo "244251 $3 rc=$?" >> "$OUT/progress.log"
}
run166 () {
  local extra=""
  [ "${4:-}" != "" ] && extra="--selftrack $4"
  timeout 1800 $PY eval_gse166423_adult_zeroshot.py --max-windows 100 --hole-width "$1" --device "$2" $extra \
     --out-dir "$OUT/gse166423/$3" > "$OUT/log_166423_$3.txt" 2>&1
  echo "166423 $3 rc=$?" >> "$OUT/progress.log"
}
: > "$OUT/progress.log"

( run244 0 cuda:0 hole0; run244 10 cuda:0 hole10; run244 25 cuda:0 hole25; echo B1DONE >> "$OUT/progress.log" ) &
( run244 50 cuda:1 hole50; run244 100 cuda:1 hole100; run244 0 cuda:1 selftrack_5hmc 5hmc; run244 0 cuda:1 selftrack_5mc 5mc; echo B2DONE >> "$OUT/progress.log" ) &
( run166 0 cuda:3 hole0; run166 10 cuda:3 hole10; run166 25 cuda:3 hole25; run166 50 cuda:3 hole50; run166 100 cuda:3 hole100; run166 0 cuda:3 selftrack_5hmc 5hmc; run166 0 cuda:3 selftrack_5mc 5mc; echo B3DONE >> "$OUT/progress.log" ) &
wait
echo ALLDONE >> "$OUT/progress.log"
