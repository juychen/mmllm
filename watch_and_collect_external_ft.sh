#!/bin/bash
# Wait until both external FT campaigns are done, then collect the summary table.
#   campaign A: run_remaining_ext.sh  -> "all remaining external FT finished"
#   campaign B: run_purkinje_mbwhole.sh -> "purkinje mbwhole series ALL FINISHED"
# Poll every 10 min, give up after 96 h. Leaves a marker file for later checks.
cd /home/junyichen/code/mmllm || exit 1
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2
LOG=/home/junyichen/logs/watch_collect_external_ft.out
: > "$LOG"
deadline=$(( $(date +%s) + 96*3600 ))
while [[ $(date +%s) -lt $deadline ]]; do
  a=$(ls -t /home/junyichen/logs/remaining_ext_2*.out 2>/dev/null | head -1)
  b=$(ls -t /home/junyichen/logs/purkinje_mbwhole_2*.out 2>/dev/null | head -1)
  da=0; db=0
  [[ -n "$a" ]] && grep -q "all remaining external FT finished" "$a" && da=1
  [[ -n "$b" ]] && grep -q "purkinje mbwhole series ALL FINISHED" "$b" && db=1
  echo "[$(date '+%F %T')] A=$da B=$db" >> "$LOG"
  if [[ $da -eq 1 && $db -eq 1 ]]; then
    echo "[$(date '+%F %T')] both campaigns finished, collecting" >> "$LOG"
    python -u collect_external_ft.py >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] DONE" >> "$LOG"
    exit 0
  fi
  sleep 600
done
echo "[$(date '+%F %T')] TIMEOUT after 96h (A=$da B=$db)" >> "$LOG"
