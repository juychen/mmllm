#!/usr/bin/env bash
set -u
cd /home/junyichen/code/mmllm
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
OUT=deliverables/external_zs_2026-11-17
G244=$OUT/gse244251; G166=$OUT/gse166423; G279=$OUT/gse279860
mkdir -p "$G244" "$G166" "$G279"

# ---- GSE244251 (mouse neuron/astro/microglia, 300 windows/cell) on cuda:0
(
  for h in 0 10 25 50 100; do
    $PY eval_gse244251_zeroshot.py --max-windows 300 --hole-width $h --device cuda:0 \
        --out-dir "$G244/hole$h" > "$OUT/log_244251_hole$h.txt" 2>&1
    echo "244251 hole$h rc=$?"
  done
  for t in 5hmc 5mc; do
    $PY eval_gse244251_zeroshot.py --max-windows 300 --hole-width 0 --selftrack $t --device cuda:0 \
        --out-dir "$G244/selftrack_$t" > "$OUT/log_244251_selftrack_$t.txt" 2>&1
    echo "244251 selftrack_$t rc=$?"
  done
) > "$OUT/driver_244251.log" 2>&1 &
P1=$!

# ---- GSE166423 (human Purkinje, 100 windows) on cuda:3
(
  for h in 0 10 25 50 100; do
    $PY eval_gse166423_adult_zeroshot.py --max-windows 100 --hole-width $h --device cuda:3 \
        --out-dir "$G166/hole$h" > "$OUT/log_166423_hole$h.txt" 2>&1
    echo "166423 hole$h rc=$?"
  done
  for t in 5hmc 5mc; do
    $PY eval_gse166423_adult_zeroshot.py --max-windows 100 --hole-width 0 --selftrack $t --device cuda:3 \
        --out-dir "$G166/selftrack_$t" > "$OUT/log_166423_selftrack_$t.txt" 2>&1
    echo "166423 selftrack_$t rc=$?"
  done
) > "$OUT/driver_166423.log" 2>&1 &
P2=$!

# ---- GSE279860 (mouse CBM_2 / CBM_3, rep1 each, 300 windows) on cuda:6
(
  B=/data1st1/junyi/methdata/GSE279860_finetune_input
  for s in CBM_2 CBM_3; do
    for h in 0 10 25 50 100; do
      $PY eval_external_zs.py --m5c $B/${s}_rep1_5mC_mm10.bedgraph.gz \
          --hm5c $B/${s}_rep1_5hmC_mm10.bedgraph.gz --mask-bp $h --value-scale 0.01 \
          --max-windows 300 --device cuda:6 --tag ${s}_hole$h \
          --out-json "$G279/${s}_hole$h.json" --out-npz "$G279/${s}_hole$h.npz" \
          > "$OUT/log_279860_${s}_hole$h.txt" 2>&1
      echo "279860 $s hole$h rc=$?"
    done
    for t in 5hmc 5mc; do
      $PY eval_external_zs.py --m5c $B/${s}_rep1_5mC_mm10.bedgraph.gz \
          --hm5c $B/${s}_rep1_5hmC_mm10.bedgraph.gz --mask-bp 0 --selftrack $t --value-scale 0.01 \
          --max-windows 300 --device cuda:6 --tag ${s}_selftrack_$t \
          --out-json "$G279/${s}_selftrack_$t.json" --out-npz "$G279/${s}_selftrack_$t.npz" \
          > "$OUT/log_279860_${s}_selftrack_$t.txt" 2>&1
      echo "279860 $s selftrack_$t rc=$?"
    done
  done
) > "$OUT/driver_279860.log" 2>&1 &
P3=$!

wait $P1 $P2 $P3
echo ALL DONE
