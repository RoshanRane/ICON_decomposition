#!/bin/bash
#SBATCH --job-name=01-prepare-data
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-08:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Generates the 6 ToyBrains scenarios (dataset/ + DAG configs) and the 30 training configs.
# Needs the ToyBrains library (v1.1.0) at ${TOYBRAINS_DIR} (see README.md).
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_01-prepare-data.sh      → full run (5000 samples/scenario, 6 scenarios)
#   bash script_01-prepare-data.sh -d   → debug run (100 samples, 1 scenario, tails log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --job-name="01-prepare-data-debug" --output="_slurm/01-prepare-data-debug.out" --error="_slurm/01-prepare-data-debug.out" --export=ALL,ICON_DEBUG=1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "[ERROR] job submission failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID}"
        LOG="_slurm/01-prepare-data-debug.out"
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

echo "[$(date)] Generating ToyBrains dataset scenarios (debug=${ICON_DEBUG:-0})"
python 01_prepare_data.py $DEBUG_FLAG

if [[ "${ICON_DEBUG:-0}" != "1" ]]; then
    echo "[$(date)] Generating flat training configs for all (dataset, architecture) combos"
    python configs/_generate_train_configs.py
fi

echo "[$(date)] Done — datasets in dataset/, DAG configs + training configs in configs/"
