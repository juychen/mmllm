#!/usr/bin/env bash
# Queue: wait for the already-running AMY pair, then run HPF pair, then PFC pair.
# After each group's coverage pass finishes, convert counts -> per-L1 bigWigs and
# validate against the deeptools bulk bigWig.
set -o pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

ROOT=/data2st1/junyi/output/rna1112
COUNTS=$ROOT/counts
LOGS=$ROOT/logs
BWDIR=$ROOT/l1_tracks
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
CODE=/home/junyichen/code/mmllm
mkdir -p "$COUNTS" "$LOGS" "$BWDIR"

bulk_bw() {  # group -> existing deeptools bulk bigWig
  local g=$1 reg=${1%%_*}
  case "$reg" in
    AMY) echo /data2st1/junyi/output/sn0615/BULK_AMY/${reg}_${g##*_}.bw ;;
    HPF) echo /data2st1/junyi/output/sn0615/BULK_HPF/HPF_${g##*_}.bw ;;
    PFC) echo /data2st1/junyi/output/sn0615/BULK_PFC/PFC_${g##*_}.bw ;;
  esac
}

wait_group() {  # wait until counts finished (meta.tsv appears)
  local g=$1
  while [ ! -s "$COUNTS/$g.meta.tsv" ]; do
    if ! pgrep -f "rna_l1_coverage --prefix $COUNTS/$g " >/dev/null; then
      echo "[$(date +%F' '%T)] WARN $g: coverage process gone without meta.tsv"
      return 1
    fi
    sleep 60
  done
  echo "[$(date +%F' '%T)] $g coverage done"
}

finalize() {  # counts -> bigWigs + validation
  local g=$1
  local bulk; bulk=$(bulk_bw "$g")
  echo "[$(date +%F' '%T)] writing bigWigs for $g (bulk=$bulk)"
  "$PY" "$CODE/rna_l1_bins_to_bw.py" --prefix "$COUNTS/$g" --bulk "$bulk" \
      --out-dir "$BWDIR" >> "$LOGS/${g}_bw.log" 2>&1 \
    && echo "[$(date +%F' '%T)] $g bigWigs done" \
    || echo "[$(date +%F' '%T)] ERROR $g bigWig conversion failed (see $LOGS/${g}_bw.log)"
  "$PY" "$CODE/rna_l1_validate.py" --group "$g" --tracks-dir "$BWDIR" --bulk "$bulk" \
      --chroms chr8,chr19 >> "$LOGS/${g}_validate.log" 2>&1 \
    && echo "[$(date +%F' '%T)] $g validation done" \
    || echo "[$(date +%F' '%T)] ERROR $g validation failed"
}

run_pair() {  # launch two groups in parallel, wait for both, finalize each
  local a=$1 b=$2
  for g in "$a" "$b"; do
    [ -s "$COUNTS/$g.meta.tsv" ] && continue
    pgrep -f "rna_l1_coverage --prefix $COUNTS/$g " >/dev/null && continue
    nohup "$CODE/run_rna_l1_bulk.sh" "$g" 6 > "$LOGS/$g.log" 2>&1 &
    echo "[$(date +%F' '%T)] launched $g pid $!"
    sleep 3
  done
  wait_group "$a"; ( finalize "$a" ) &
  wait_group "$b"; ( finalize "$b" ) &
  wait
}

echo "[$(date +%F' '%T)] queue start"
# AMY pair is already running from an earlier session; just wait for it
wait_group AMY_MC && finalize AMY_MC
wait_group AMY_MW && finalize AMY_MW
run_pair HPF_MC HPF_MW
run_pair PFC_MC PFC_MW
echo "[$(date +%F' '%T)] queue done"
