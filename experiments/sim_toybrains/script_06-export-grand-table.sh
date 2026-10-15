#!/bin/bash
#SBATCH --job-name=06-export-grand-table
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-00:30
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Optional: exports the normalized "grand table" (fact table + scenarios/checkpoints/gt_var/icon-unexplained
# lookup tables, see 06_export_grand_table.py's own docstring) from every checkpoint's own
# metametadata.json. Not read by 05_show_results.ipynb. CPU-only, I/O-bound, and cheap (~10s for all
# 90 checkpoints on a login node) -- rerun this alone whenever any of steps 1-4 change any metametadata.json.
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_06-export-grand-table.sh      → full run (all 90 checkpoints) -> figures/
#   bash script_06-export-grand-table.sh -d   → debug run (first 2 checkpoints) -> figures/_debugmode/, tails log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --job-name="06-export-grand-table-debug" --output="_slurm/06-export-grand-table-debug.out" --error="_slurm/06-export-grand-table-debug.out" --export=ALL,ICON_DEBUG=1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "[ERROR] job submission failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID}"
        LOG="_slurm/06-export-grand-table-debug.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

echo "[$(date)] Exporting grand table from every checkpoint's metametadata.json (debug=${ICON_DEBUG:-0})"

python 06_export_grand_table.py $DEBUG_FLAG

echo "[$(date)] Done — see figures/toybrains_results_grand_table*.{csv,parquet}"
