#!/bin/bash
# Snapshot the per-epoch "last" checkpoint so every epoch can be re-scored later
# (needed to pick a Pareto point between CpG-island windows and genome-wide tiles).
#   snapshot_ckpts.sh "<glob of last ckpt>" <dest dir>
GLOB="$1"; DEST="$2"; N=0; PREV=""
mkdir -p "$DEST"
while true; do
  sleep 60
  LAST=$(ls -t $GLOB 2>/dev/null | head -1)
  [[ -n "$LAST" && -s "$LAST" ]] || continue
  STAMP="$(stat -c '%s-%Y' "$LAST")"
  [[ "$STAMP" == "$PREV" ]] && continue
  AGE=$(( $(date +%s) - $(stat -c '%Y' "$LAST") ))
  [[ $AGE -lt 90 ]] && continue
  N=$((N+1))
  cp -f "$LAST" "$DEST/epoch_${N}_$(stat -c '%Y' "$LAST").pt" 2>/dev/null && PREV="$STAMP"
done
