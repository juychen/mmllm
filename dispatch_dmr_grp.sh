#!/bin/bash
if [[ ${1:-} == --full ]]; then shift; exec bash "$(dirname "$0")/run_dmr_full.sh" "$@"; fi
set +u
cd /home/junyichen/code/mmllm
GPUS=(0 1 2 3 6 7)
JOBS=()
for b in AMY HIP PFC; do for c in MC MW; do for h in 5hmc 5mc; do JOBS+=("$b $c $h"); done; done; done
i=0; running=0; declare -A PP
for j in "${JOBS[@]}"; do
  set -- $j; b=$1; c=$2; h=$3
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do sleep 30; done
  bash run_dmr_jobs2.sh "$b" "$c" "$h" "$g" &
  echo "[dispatch] $b $c $h -> cuda:$g pid=$! $(date '+%F %T')"
  i=$((i+1)); sleep 20
done
wait
echo "[dispatch] all done $(date '+%F %T')"
