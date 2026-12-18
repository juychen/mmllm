#!/usr/bin/env bash
# Usage: bash dispatch_dmr_grp.sh --full output/<run> <gpu> [gpu ...]
set -euo pipefail
cd "$(dirname "$0")"
root=${1:?Specify an output directory}
shift
(( $# )) || { echo "Specify at least one free GPU index" >&2; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${DMR_PYTHON:-/home/junyichen/anaconda3/envs/evo2/bin/python}
mkdir -p "$root/logs"
exec 9>"$root/run.lock"
flock -n 9 || { echo "Already running in $root" >&2; exit 1; }
if [[ ! -s "$root/AMY.plan.csv" || ! -s "$root/HIP.plan.csv" || ! -s "$root/PFC.plan.csv" ]]; then
    "$py" -u dmr_full_plan.py "$root"
fi
groups=(AMY_MC AMY_MW PFC_MC HIP_MC HIP_MW PFC_MW)
gpus=("$@")
run_groups() {
    local i group attempt gpu=${gpus[$1]} status=0
    for ((i=$1;i<${#groups[@]};i+=${#gpus[@]})); do
        group=${groups[$i]}
        for attempt in 1 2; do
            echo "$(date '+%F %T') GPU $gpu $group attempt $attempt"
            if CUDA_VISIBLE_DEVICES="$gpu" "$py" -u xai_dmr_full.py "$root" "$group" >>"$root/logs/$group.log" 2>&1; then
                echo "$(date '+%F %T') $group done"
                break
            fi
            echo "$(date '+%F %T') $group failure, see $root/logs/$group.log" >&2
            if ((attempt == 2)); then status=1; else sleep 15; fi
        done
    done
    return "$status"
}
pids=()
for i in "${!gpus[@]}"; do
    run_groups "$i" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0)) || exit "$status"
"$py" -u audit_dmr_full.py "$root"
echo "$(date '+%F %T') All groups verified"
