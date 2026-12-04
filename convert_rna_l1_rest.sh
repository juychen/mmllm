#!/usr/bin/env bash
# Convert the remaining count sets into per-L1 bigWigs + validate (sequential: the
# box's network link is the bottleneck, so parallelism does not help).
set -o pipefail
source /home/junyichen/anaconda3/etc/profile.d/conda.sh
conda activate evo2

ROOT=/data2st1/junyi/output/rna1112
PY=/home/junyichen/anaconda3/envs/evo2/bin/python
CODE=/home/junyichen/code/mmllm
LOGS=$ROOT/logs

for g in AMY_MC AMY_MW HPF_MC HPF_MW PFC_MC; do
  reg=${g%%_*}; cond=${g##*_}
  case "$reg" in
    AMY) bulk=/data2st1/junyi/output/sn0615/BULK_AMY/AMY_${cond}.bw ;;
    HPF) bulk=/data2st1/junyi/output/sn0615/BULK_HPF/HPF_${cond}.bw ;;
    PFC) bulk=/data2st1/junyi/output/sn0615/BULK_PFC/PFC_${cond}.bw ;;
  esac
  echo "[$(date +%F' '%T)] $g -> bw (bulk=$bulk)"
  if "$PY" "$CODE/rna_l1_bins_to_bw.py" --prefix "$ROOT/counts/$g" --bulk "$bulk" \
        --out-dir "$ROOT/l1_tracks" > "$LOGS/${g}_bw.log" 2>&1; then
    echo "[$(date +%F' '%T)] $g bw OK"
  else
    echo "[$(date +%F' '%T)] $g bw FAILED"; tail -3 "$LOGS/${g}_bw.log"; continue
  fi
  if "$PY" "$CODE/rna_l1_validate.py" --group "$g" --tracks-dir "$ROOT/l1_tracks" \
        --bulk "$bulk" --chroms chr8,chr19 > "$LOGS/${g}_validate.log" 2>&1; then
    echo "[$(date +%F' '%T)] $g validation OK"
  else
    echo "[$(date +%F' '%T)] $g validation FAILED"
  fi
done
echo "[$(date +%F' '%T)] all conversions done"
