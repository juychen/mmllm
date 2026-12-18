#!/bin/bash
# Relaunch the mouse Purkinje series on the FINAL recipe (pool6 mbwhole init +
# mixed-width 15% budget masking + whole-track 5hmC), one after another on GPU7:
#   P0 -> P7 -> Adult
# GPU7 was running P0 under the old 11-02 recipe; that run was killed at 11:52
# so all three points share one recipe (user decision, 12-10 11:50).
set +u
cd /home/junyichen/code/mmllm || exit 1
TS="$(date +%Y-%m-%d-%H-%M-%S)"
LOG="/home/junyichen/logs/purkinje_mbwhole_${TS}.out"
touch "$LOG"
echo "[$(date)] purkinje mbwhole series start: P0 -> P7 -> Adult | gpu=7" | tee -a "$LOG"
for S in P0 P7 Adult; do
  echo "[$(date)] >>> start $S" | tee -a "$LOG"
  GPU=7 SAMPLE="$S" SAMPLE_SIZES=80137 NUM_EPOCHS=30 LR=1e-4 BATCH_SIZE=32 NUM_WORKERS=8 \
    bash finetune_gse166423_mbwhole.sh 2>&1 | tee -a "$LOG"
  echo "[$(date)] <<< end $S rc=${PIPESTATUS[0]}" | tee -a "$LOG"
done
echo "[$(date)] purkinje mbwhole series ALL FINISHED" | tee -a "$LOG"
