#!/bin/bash
#SBATCH --job-name=04-run-backend
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-04:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# "ukbb*" matches all kept experiment configs (brain age + alcohol binge)
CONFIG_FILTER="ukbb*"
TRIAL_FILTER="*"
CKPT_FILTER="best"
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_04-run-backend.sh      → normal run
#   bash script_04-run-backend.sh -d   → debug run (tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} "$0" | awk '{print $NF}')
    echo "Submitted job ${JOB_ID}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/04-run-backend-${JOB_ID}.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    fi
    exit 0
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

echo "[$(date)] Running DeepRepViz backend metrics (ICON + linear probe) on all models"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

python 04_runDeepRepVizBackend.py \
    -cf "$CONFIG_FILTER" \
    -tf "$TRIAL_FILTER" \
    -ckf "$CKPT_FILTER" \
    -m icon lin_probe \
    -ud holdout \
    -j 10 \
    -c dataset/concepts_n40k_confounds.csv \
    $DEBUG_FLAG

echo "[$(date)] Done — ICON and linear probe metrics complete"
