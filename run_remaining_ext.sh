#!/bin/bash
# Run the remaining untrained samples of GSE212634 (OC2/3/4, ON2/3/4) and
# GSE166423 (P0, P7). One sample at a time per free GPU, two per slot.
# GPUs 0,1,3,7 were empty on 2026-12-10 11:30; 2,4,5,6 belong to other jobs.
set +u
cd /home/junyichen/code/mmllm || exit 1
TS="$(date +%Y-%m-%d-%H-%M-%S)"
MASTER="/home/junyichen/logs/remaining_ext_${TS}.out"

slot_212634() {  # gpu sample...
  local gpu=$1; shift
  for s in "$@"; do
    echo "[$(date +%H:%M:%S)] slot gpu${gpu} -> $s" | tee -a "$MASTER"
    SAMPLE="$s" GPU="$gpu" bash ./finetune_gse212634.sh
    sleep 10
  done
}
slot_166423() {
  local gpu=$1; shift
  for s in "$@"; do
    echo "[$(date +%H:%M:%S)] slot gpu${gpu} -> Purkinje_$s" | tee -a "$MASTER"
    SAMPLE="$s" GPU="$gpu" bash ./finetune_gse166423.sh
    sleep 10
  done
}

echo "[$(date)] start remaining external FT: OC2/3/4 ON2/3/4 P0/P7 (master=$MASTER)" | tee -a "$MASTER"
slot_212634 0 OC2 ON2 &
slot_212634 1 OC3 ON3 &
slot_212634 3 OC4 ON4 &
slot_166423 7 P0 P7 &
wait
echo "[$(date)] all remaining external FT finished" | tee -a "$MASTER"
